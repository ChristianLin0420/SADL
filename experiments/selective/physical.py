"""Evaluate fixed policies on independent, paired physical outcomes."""

import pandas as pd
import numpy as np
import torch, time, json
from .logged import E, OLD, MODELS, FOLDER, LEVELS
from .screen import interval
from experiments.use.env import sample, advance
from experiments.use.replay import distance, tasks
from experiments.rank.screen import digest
from experiments.rank.evaluate import score
from experiments.preservation.bank import receipt
from mh_peira_svreg.override import features, policies


def natural(s, r):
    d = sample(s, "scarce", r, 133, 32)
    rng = np.random.default_rng(s + 134000000)
    ix = rng.choice(32 * 128, 96, replace=False)
    x = d["observations"][:, :-1].reshape(-1, 32)[ix]
    start = d["states"][:, :-1].reshape(-1, 8)[ix].astype(float)
    a = rng.uniform(-np.pi, np.pi, 96)
    gs = np.stack([start, start])
    gs[:, :, 2:4] += (
        np.array([1, -1])[:, None, None] * 0.5 * np.c_[np.cos(a), np.sin(a)]
    )
    goal = gs @ d["mixing"].T + 0.05 * rng.normal(size=x.shape)
    u = rng.normal(size=(96, 32, 5, 2))

    def paths(gen, n):
        state = np.repeat(start[None, :, None], 32, axis=2)
        for j in range(5):
            state = advance(
                state, u[None, :, :, j], r, gen.normal(size=(n, 96, 1, 8)), "scarce"
            )
        return state

    return x, start, gs, goal, u, paths(rng, 1)[0], d["mixing"], paths


def reference(paths, s, gs, x, goal, M, U):
    rng = np.random.default_rng(s)
    y = paths(rng, 128)
    projected = np.linalg.norm(
        y @ (M.T @ U)
        + rng.normal(size=(128, 96, 1, 32)) * 0.05 @ U
        - (goal[0] @ U)[None, :, None],
        axis=-1,
    ).mean(0)
    physical = np.linalg.norm(
        y[:, :, :, 2:4] - gs[0, None, :, None, 2:4], axis=-1
    ).mean(0)
    return projected, physical


@torch.no_grad()
def main(device="cuda"):
    dev = receipt() if device == "cuda" else dict(device="cpu")

    def tensor(v):
        return torch.as_tensor(v, device=device, dtype=torch.float64)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    threshold = json.loads((E / "threshold.json").read_text())["threshold"]
    ft = dict(np.load(OLD / "scarce_11200.npz"))
    weights = {m: dict(np.load(FOLDER / (m + ".npz"))) for m in MODELS}
    aold = pd.read_csv(OLD / "scarce_11200_dev_goals.csv.gz")
    rows = []
    ranks = []
    traces = []
    perf = []
    cal = []
    times = []
    for i, r in enumerate(ft["radius"]):
        s = 11200 + i
        for panel, off in [("archive", 67), ("balanced", 131), ("natural", 133)]:
            x, start, gs, goal, u, y, M, paths = (
                natural(s, r) if panel == "natural" else tasks(s, "scarce", r, off)
            )
            true = np.stack([distance(y[:, :, 2:4], g[:, 2:4]) for g in gs])
            obs = ft["full0"][i]
            idx = np.arange(len(start))
            if panel != "archive":
                proj, phys = reference(
                    paths, s + off * 1000000 + 300000000, gs, x, goal, M, obs
                )
            xg = tensor(x)
            ug = tensor(u)
            gg = tensor(goal)
            for m in MODELS:
                w = {k: tensor(v[i]) for k, v in weights[m].items()}
                coeff = np.load(E / "calibrators" / f"{s}_{m}.npz")
                beta, q, sd = [tensor(coeff[k]) for k in ("beta", "cuts", "scale")]

                def predict(g):
                    raw, z = features(w, xg, g, ug)
                    pred = (z @ beta).clamp_min(0)
                    a, rho = policies(raw, pred, q, sd, LEVELS)
                    return raw, pred, a, rho

                raw, pred, acts, rho = predict(gg[0])
                raw2, _, other, _ = predict(gg[1])
                if panel == "balanced":
                    sync()
                    tic = time.perf_counter()
                    for j in range(10):
                        predict(gg[0])
                    sync()
                    times.append(
                        dict(
                            seed=s,
                            model=m,
                            ms_per_bank=(time.perf_counter() - tic) * 1000 / 960,
                        )
                    )
                raw = raw.cpu().numpy()
                pred = pred.cpu().numpy()
                rho = rho.cpu().numpy()
                mu = pred.mean(-1)
                base = acts["whole"].cpu().numpy()
                if panel == "archive":
                    np.testing.assert_array_equal(
                        base, aold[aold.seed == s][m + "_action"]
                    )
                if panel != "archive":
                    for order, arr in [("whole", raw), ("corrected", mu)]:
                        for j, ids in enumerate(arr.argsort(1).T):
                            center = lambda v: (v[idx, ids] - v.mean(1)).mean()
                            ranks.append(
                                dict(
                                    seed=s,
                                    panel=panel,
                                    model=m,
                                    order=order,
                                    rank=j + 1,
                                    predicted=center(mu),
                                    projected=center(proj),
                                    physical=center(phys),
                                    score=center(arr),
                                )
                            )
                    for k in [2, 4, 8, 16, 32]:
                        # Rescore at the smaller candidate count because the gap feature changes.
                        a, z = features(w, xg, gg[0], ug[:, :k])
                        p = (z @ beta).clamp_min(0)
                        call, _ = policies(a, p, q, sd, LEVELS)
                        alt = call[threshold].cpu().numpy()
                        begin = call["whole"].cpu().numpy()
                        val = p.mean(-1).cpu().numpy()

                        def advantage(v):
                            return (v[idx, alt] - v[idx, begin]).mean()

                        cal.append(
                            dict(
                                panel=panel,
                                seed=s,
                                model=m,
                                k=k,
                                override=(alt != begin).mean(),
                                predicted=advantage(val),
                                projected=advantage(proj),
                                physical=advantage(phys),
                                regret_change=advantage(true[0]),
                            )
                        )
                for key, action in acts.items():
                    c = action.cpu().numpy()
                    o = other[key].cpu().numpy()
                    v = true[0, idx, c]
                    reg = v - true[0].min(1)
                    d = v - true[0, idx, base]
                    mov = np.linalg.norm(y[idx, c, :2] - start[:, :2], axis=1)
                    benefit = 0.5 * (
                        true[0, idx, o] - v + true[1, idx, c] - true[1, idx, o]
                    )
                    rec = dict(
                        seed=s,
                        model=m,
                        panel=panel,
                        policy=key,
                        regret=reg.mean(),
                        success=(v <= 0.2).mean(),
                        coverage=(true[0].min(1) <= 0.2).mean(),
                        movement=mov.mean(),
                        benefit=benefit.mean(),
                        change=d.mean(),
                        override=(c != base).mean(),
                        worse=(d > 1e-8).mean(),
                        better=(d < -1e-8).mean(),
                        gain=((v <= 0.2) & (true[0, idx, base] > 0.2)).sum(),
                        loss=((v > 0.2) & (true[0, idx, base] <= 0.2)).sum(),
                        p95=np.quantile(d, 0.95),
                        tail=d[np.argsort(d)[-5:]].mean(),
                        contact_rate=(
                            np.linalg.norm(start[:, :2] - start[:, 2:4], axis=1) < r
                        ).mean(),
                    )
                    if panel != "natural":
                        rec.update(
                            contact=reg[:32].mean(),
                            near=reg[32:64].mean(),
                            far=reg[64:].mean(),
                        )
                    if panel != "archive":
                        diff = lambda z: (z[idx, c] - z[idx, base])
                        rec.update(
                            predicted=diff(mu).mean(),
                            projected=diff(proj).mean(),
                            physical=diff(phys).mean(),
                            error=np.abs(diff(mu) - diff(proj)).mean(),
                        )
                    rows.append(rec)
                    if key == threshold:
                        frame = dict(
                            seed=s,
                            panel=panel,
                            model=m,
                            bank=digest(x, u, goal, y),
                            task=idx,
                            base=base,
                            choice=c,
                            opposite=o,
                            ratio=rho,
                            regret=reg,
                            delta=d,
                            distance=v,
                            base_distance=true[0, idx, base],
                            movement=mov,
                            benefit=benefit,
                        )
                        if panel != "archive":
                            frame.update(
                                predicted=diff(mu),
                                projected=diff(proj),
                                physical=diff(phys),
                            )
                        traces.append(pd.DataFrame(frame))
        print(s, flush=True)
    for name, a in [("policy", rows), ("ranks", ranks), ("size", cal), ("time", times)]:
        pd.DataFrame(a).to_csv(E / (name + ".csv"), index=False)
    pd.concat(traces).to_csv(E / "choices.csv.gz", index=False)
    (E / "physical_device.json").write_text(json.dumps(dev, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
