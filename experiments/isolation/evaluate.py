"""Frozen rollout and prospective goal evaluation. Simulator labels are for scoring only."""

from .heads import job, E, Heads, expected
from .identify import ROOT, OLD
from experiments.use.env import sample, advance
from experiments.use.replay import tasks, commands
from experiments.rank.screen import digest
from experiments.preservation.bank import receipt
import pandas as pd, numpy as np, torch, json, time


def natural(s, r):
    d = sample(s, "scarce", r, 173, 32)
    rng = np.random.default_rng(s + 174000000)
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


def norm(x):
    return np.linalg.norm(x, axis=-1)


def top(scores, raw, k=4):
    ids = raw.argsort(axis=-1)[..., :k]
    best = np.take_along_axis(scores, ids, -1).argmin(-1)
    return np.take_along_axis(ids, best[..., None], -1)[..., 0]


def references(paths, seed, M, U, goal, gs):
    rng = np.random.default_rng(seed)
    y = paths(rng, 128)
    xx = y @ (M.T @ U) + rng.normal(size=(128, 96, 1, 32)) * 0.05 @ U
    phys = np.array([norm(y[..., 2:4] - g[None, :, None, 2:4]).mean(0) for g in gs])
    proj = np.array([norm(xx - (g @ U)[None, :, None]).mean(0) for g in goal])
    return y, phys, proj


@torch.no_grad()
def main():
    stage = "archive"
    dev = receipt()
    tic = time.time()
    seeds, folder, names, radii, bases = job(stage)
    old = pd.read_csv(ROOT / "selective/evidence/choices.csv.gz")
    old = old[old.panel == "balanced"]
    out = E / stage
    rows = []
    traces = []
    curves = []
    diag = []
    sizes = []
    ix = np.arange(96)
    n = len(names)

    def t(a):
        return torch.as_tensor(a, device="cuda", dtype=torch.float32)

    for i, s in enumerate(seeds):
        U = bases["quiet256"][i]
        active = bases["quieton256"][i]
        r = radii[i]
        w = [
            {k: v[i].astype(float) for k, v in np.load(folder / (m + ".npz")).items()}
            for m in names
        ]
        W = np.stack([v["encoder"].T for v in w])
        weights = np.load(out / f"{s}.npz")
        net = Heads(3, n, s, "cuda")
        net.load_state_dict(
            {k: t(v) for k, v in weights.items() if k.startswith("net.")}
        )
        fit = sample(s, "scarce", r, 163, 128)
        X = fit["observations"].reshape(-1, 32).astype(float)
        C = np.cov(X.T, bias=True)
        M = fit["mixing"].astype(float)
        for panel, o in [("archive", 131), ("balanced", 171), ("natural", 173)]:
            x, start, gs, goal, u, y, _, paths = (
                natural(s, r) if panel == "natural" else tasks(s, "scarce", r, o)
            )
            # Preserve the float32 simulator mixing for the archived panel hash.
            bank = digest(x, u, goal, y)
            true = np.array([norm(y[..., 2:4] - g[:, None, 2:4]) for g in gs])
            cover = true[0].min(-1)
            yy, phys, proj = references(
                paths, s + o * 1000000 + 500000000, M, U, goal, gs
            )
            inputs = np.concatenate(
                [
                    np.broadcast_to((x @ W)[:, :, None, :], (n, 96, 32, 3)),
                    np.broadcast_to(u.reshape(96, 32, 10), (n, 96, 32, 10)),
                ],
                -1,
            )
            par = net(
                (t(inputs.reshape(n, -1, 13)) - t(weights["center"]))
                / t(weights["scale"])
            )
            values = np.stack(
                [
                    expected(
                        par,
                        t(
                            np.broadcast_to(((g - x) @ U)[:, None, :], (96, 32, 2))
                            .copy()
                            .reshape(1, -1, 2)
                        ).expand(n, -1, -1),
                        t(weights["eps"]),
                    )
                    .view(3, n, 96, 32)
                    .cpu()
                    .numpy()
                    for g in goal
                ]
            )
            touch = norm(start[:, :2] - start[:, 2:4]) < r
            for j, m in enumerate(names):
                z = commands(w[j], x, u)
                B = W[j]
                D = np.linalg.solve(B.T @ C @ B + 0.001 * np.eye(3), B.T @ C @ U)
                raw = norm(z[None] - (goal @ B)[:, :, None])
                base = raw.argmin(-1)
                scores = {
                    "whole": raw,
                    "decoded": norm(z[None] @ D - (goal @ U)[:, :, None]),
                    "point": values[:, 0, j],
                    "gauss": values[:, 1, j],
                    "mix": values[:, 2, j],
                    "physical_ref": phys,
                    "target_ref": proj,
                }
                if panel == "balanced":
                    # Idealized target decoded from simulated latent states, with a common noisy goal.
                    latent = yy @ (M.T @ B @ D)
                    scores["latent_ref"] = np.stack(
                        [norm(latent - (g @ U)[None, :, None]).mean(0) for g in goal]
                    )
                choices = {k: v.argmin(-1) for k, v in scores.items()}
                choices["short"] = top(scores["mix"], raw)
                if panel == "archive":
                    prev = old[(old.model == m) & (old.seed == s)].sort_values("task")
                    np.testing.assert_array_equal(prev.base, base[0])
                    assert bank == prev.bank.iloc[0]
                    choices["old"] = np.array([prev.choice, prev.opposite])
                    zobs = y @ M.T - goal[0, :, None]
                    for tag, V in [
                        ("archive", np.load(OLD / "scarce_11200.npz")["full0"][i]),
                        ("new", U),
                        ("oracle", M[:, 2:4]),
                    ]:
                        cost = norm(zobs @ V)
                        a = choices["old"][0]
                        p = cost[ix, a] - cost[ix, base[0]]
                        h = true[0, ix, a] - true[0, ix, base[0]]
                        test = np.abs(h) > 1e-6
                        diag.append(
                            dict(
                                seed=s,
                                model=m,
                                target=tag,
                                proxy=p.mean(),
                                actual=h.mean(),
                                mismatch=((p[test] * h[test]) < 0).mean(),
                                mae=np.abs(p - h).mean(),
                            )
                        )
                shortlist = raw[0].argsort(-1)[:, :4]
                reachable = true[0, ix[:, None], shortlist].min(1) <= 0.2
                for method, act in choices.items():
                    if not active and method in [
                        "point",
                        "gauss",
                        "mix",
                        "short",
                        "decoded",
                    ]:
                        act = base
                    a, b = act
                    v = true[0, ix, a]
                    ref = true[0, ix, base[0]]
                    diff = v - ref
                    reg = v - cover
                    mov = norm(y[ix, a, :2] - start[:, :2])
                    benefit = 0.5 * (
                        true[0, ix, b] - v + true[1, ix, a] - true[1, ix, b]
                    )
                    rows.append(
                        dict(
                            seed=s,
                            panel=panel,
                            model=m,
                            method=method,
                            regret=reg.mean(),
                            success=(v <= 0.2).mean(),
                            coverage=(cover <= 0.2).mean(),
                            available=reachable.mean(),
                            gain=((v <= 0.2) & (ref > 0.2)).sum(),
                            loss=((v > 0.2) & (ref <= 0.2)).sum(),
                            movement=mov.mean(),
                            benefit=benefit.mean(),
                            override=(a != base[0]).mean(),
                            tail=np.sort(diff)[-5:].mean(),
                            contact=reg[touch].mean() if touch.any() else np.nan,
                            near=reg[32:64].mean() if panel != "natural" else np.nan,
                            far=reg[64:].mean() if panel != "natural" else np.nan,
                            delta=diff.mean(),
                            physical=(phys[0, ix, a] - phys[0, ix, base[0]]).mean(),
                            projected=(proj[0, ix, a] - proj[0, ix, base[0]]).mean(),
                        )
                    )
                    if method in ["whole", "mix", "short"]:
                        traces.append(
                            pd.DataFrame(
                                dict(
                                    seed=s,
                                    panel=panel,
                                    model=m,
                                    method=method,
                                    bank=bank,
                                    task=ix,
                                    action=a,
                                    mirror=b,
                                    distance=v,
                                    baseline=ref,
                                    regret=reg,
                                    movement=mov,
                                    covered=cover <= 0.2,
                                    available=reachable,
                                )
                            )
                        )
                if panel == "balanced":
                    for method in ["point", "gauss", "mix"]:
                        cost = scores[method][0]
                        for rank, k in enumerate(cost.argsort(1).T):

                            def centered(b):
                                return (b[ix, k] - b.mean(-1)).mean()

                            curves.append(
                                dict(
                                    seed=s,
                                    model=m,
                                    method=method,
                                    rank=rank + 1,
                                    predicted=centered(cost),
                                    projected=centered(proj[0]),
                                    physical=centered(phys[0]),
                                    mae=np.abs(cost[ix, k] - proj[0, ix, k]).mean(),
                                )
                            )
                    for k in (2, 4, 8, 16, 32):
                        b = raw[0, :, :k].argmin(1)
                        for method, a in [
                            ("mix", scores["mix"][0, :, :k].argmin(1)),
                            ("short", top(scores["mix"][0, :, :k], raw[0, :, :k])),
                        ]:

                            def delta(q):
                                return (q[ix, a] - q[ix, b]).mean()

                            sizes.append(
                                dict(
                                    seed=s,
                                    model=m,
                                    k=k,
                                    method=method,
                                    predicted=delta(scores["mix"][0]),
                                    projected=delta(proj[0]),
                                    physical=delta(phys[0]),
                                    realized=delta(true[0]),
                                )
                            )
        print(s, round(time.time() - tic, 2), flush=True)
    for name, data in [
        ("policy", rows),
        ("ranks", curves),
        ("fixed", diag),
        ("sizes", sizes),
    ]:
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False)
    pd.concat(traces).to_csv(out / "actions.csv.gz", index=False)
    (out / "eval_gpu.json").write_text(
        json.dumps(
            dict(
                device=dev,
                seconds=time.time() - tic,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
