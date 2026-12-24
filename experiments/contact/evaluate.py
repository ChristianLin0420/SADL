"""Paired decision audit with independent simulator references."""

from .forecast import (
    setup,
    folder,
    E,
    SEEDS,
    receipt,
    models,
    names,
    Heads,
    features,
    endpoints,
    tt,
)
from experiments.use.replay import tasks, commands
from experiments.isolation.evaluate import norm, references
from experiments.use.env import advance, sample
import numpy as np, pandas as pd, torch, json


def natural(s, r):
    d = sample(s, "scarce", r, 193, 32)
    rng = np.random.default_rng(s + 194000000)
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


@torch.no_grad()
def run():
    (E / "policy_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    rows, ranks, choices = [], [], []
    ix = np.arange(96)
    for i, s in enumerate(SEEDS):
        gen, t, n, r = setup(i)
        net = Heads(s)
        par = {k: tt(v) for k, v in np.load(E / "heads" / f"{s}.npz").items()}
        net.load_state_dict({k: par.pop(k) for k in net.state_dict()})
        rng = np.random.default_rng(s + 92717)
        eps = tt(rng.normal(size=(32, 2)))
        eps = torch.cat((eps, -eps))
        for panel, o in [("balanced", 191), ("natural", 193)]:
            x, start, gs, goal, u, y, M, paths = (
                natural(s, r) if panel == "natural" else tasks(s, "scarce", r, o)
            )
            yy, phys, proj = references(
                paths, s + o * 1000000 + 500000000, M, t.U, goal, gs
            )
            real = np.stack([norm(y[..., 2:4] - g[:, None, 2:4]) for g in gs])
            arm = norm(y[..., :2] - start[:, None, :2])
            hit = real[0] <= 0.20
            expected_hit = (norm(yy[..., 2:4] - gs[0, None, :, None, 2:4]) <= 0.2).mean(
                0
            )
            gap = norm(start[:, :2] - start[:, 2:4]) - r
            A = tt(u.reshape(-1, 5, 2))
            f = features(tt(x.repeat(32, 0)), A, par)
            mean, J = endpoints(net, f, A, par)
            samples = (
                mean.view(8, 96, 32, 1, 2) + par["sd"][:, None, None, None, None] * eps
            )
            dists = (samples[None] - tt(goal @ t.U)[:, None, :, None, None, :]).norm(
                dim=-1
            )
            costs = dists.mean(-1).cpu().numpy()
            prob = (dists[0] <= 0.2).float().mean(-1).cpu().numpy()
            for m, model in enumerate(models):
                w = {
                    k: v[i].astype(float)
                    for k, v in np.load(folder / (model + ".npz")).items()
                }
                raw = norm(
                    commands(w, x, u)[None] - (goal @ w["encoder"].T)[:, :, None]
                )
                base = raw.argmin(-1)
                orders = {"whole": raw, "physical": phys, "filter": proj}
                for j, key in enumerate(names):
                    orders[key] = costs[:, 4 * m + j]
                k = 4 * m + 2
                mask = raw.argsort(-1).argsort(-1) < 4
                orders["short"] = np.where(mask, orders["weighted"], np.inf)
                acts = {key: z.argmin(-1) for key, z in orders.items()}
                strength = norm(
                    mean[k].cpu().numpy().reshape(96, 32, 2) - (x @ t.U)[:, None]
                )
                sel = acts["weighted"]
                acts["switch"] = np.where(
                    strength[ix, sel] > par["threshold"][k].item(), sel, base
                )
                for key, (a, b) in acts.items():
                    dist = real[0, ix, a]
                    diff = dist - real[0, ix, base[0]]
                    mirrors = 0.5 * (
                        real[0, ix, b] - dist + real[1, ix, a] - real[1, ix, b]
                    )
                    reg = dist - real[0].min(-1)
                    success = dist <= 0.2
                    rows.append(
                        dict(
                            seed=s,
                            panel=panel,
                            model=model,
                            method=key,
                            regret=reg.mean(),
                            expected=(phys[0, ix, a] - phys[0].min(-1)).mean(),
                            success=success.mean(),
                            expected_success=expected_hit[ix, a].mean(),
                            coverage=hit.any(1).mean(),
                            retained=(hit & mask[0]).any(1).mean(),
                            movement=arm[ix, a].mean(),
                            override=(a != base[0]).mean(),
                            tail=np.sort(diff)[-5:].mean(),
                            mirror=mirrors.mean(),
                            **{
                                nm: reg[sl].mean() if sl.any() else np.nan
                                for nm, sl in [
                                    ("touch", gap < 0),
                                    ("near", (gap >= 0) & (gap < 0.25)),
                                    ("far", gap >= 0.25),
                                ]
                            },
                        )
                    )
                    choices.append(
                        pd.DataFrame(
                            dict(
                                seed=s,
                                panel=panel,
                                model=model,
                                method=key,
                                task=ix,
                                action=a,
                                opposite=b,
                                regret=reg,
                                success=success,
                                distance=dist,
                                arm=arm[ix, a],
                                mirror=mirrors,
                                gap=gap,
                            )
                        )
                    )
                    if key in names + ["whole"]:
                        order = orders[key][0].argsort(1)
                        for j, idx in enumerate(order.T):
                            pred = (
                                prob[4 * m + names.index(key), ix, idx]
                                if key in names
                                else np.nan * np.ones(96)
                            )
                            ranks.append(
                                dict(
                                    seed=s,
                                    panel=panel,
                                    model=model,
                                    method=key,
                                    rank=j + 1,
                                    coverage=hit[ix[:, None], order[:, : j + 1]]
                                    .any(1)
                                    .mean(),
                                    prob=pred.mean(),
                                    success=hit[ix, idx].mean(),
                                    truth=expected_hit[ix, idx].mean(),
                                    brier=((pred - hit[ix, idx]) ** 2).mean(),
                                    cost=orders[key][0, ix, idx].mean(),
                                    actual=phys[0, ix, idx].mean(),
                                )
                            )
        print(s, flush=True)
    for name, data in [("policy.csv", rows), ("ranks.csv", ranks)]:
        pd.DataFrame(data).to_csv(E / name, index=False)
    pd.concat(choices).to_csv(
        E / "choices.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )


if __name__ == "__main__":
    run()
