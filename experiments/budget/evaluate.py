"""Thirty-two candidate audit. The selector never sees simulator labels."""

from .forecast import (
    setup,
    folder,
    E,
    SEEDS,
    receipt,
    models,
    names,
    Heads,
    CostHeads,
    features,
    endpoints,
    auxiliary,
    tt,
)
from experiments.use.replay import tasks, commands
from experiments.isolation.evaluate import norm, references
from experiments.use.env import advance, sample
import numpy as np, pandas as pd, torch, json


def natural(s, r):
    d = sample(s, "scarce", r, 320, 32)
    rng = np.random.default_rng(s + 321000000)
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
def run(new):
    from .common import E as root

    global E, names
    E = root / ("new" if new else "old")
    if new:
        names = ["residual", "sampled", "separate", "paired"]
    widths = []
    (E / "policy_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    rows, ranks, choices, diagnostics = [], [], [], []
    ix = np.arange(96)
    for i, s in enumerate(SEEDS):
        gen, t, n, r = setup(i)
        net = Heads(s)
        aux = CostHeads(s + 262)
        par = {k: tt(v) for k, v in np.load(E / "heads" / f"{s}.npz").items()}
        net.load_state_dict({k: par.pop(k) for k in net.state_dict()})
        aux.load_state_dict({k: par.pop("aux" + k) for k in aux.state_dict()})
        eps = tt(np.random.default_rng(s + 661057).normal(size=(32, 2)))
        eps = torch.cat((eps, -eps))
        for panel, o in [("balanced", 318), ("natural", 320)]:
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
            mean, J, S = endpoints(net, f, A, par)
            residual = []
            for g in goal:
                sd, mv, cost, _ = auxiliary(
                    aux, f, A, mean, S, tt((g @ t.U).repeat(32, axis=0)), par
                )
                residual.append(cost.view(8, 96, 32).cpu().numpy())
            residual = np.stack(residual)
            samples = mean.view(8, 96, 32, 1, 2) + sd.view(8, 96, 32, 1, 1) * eps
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
                for j, key in enumerate(names[:4]):
                    orders[key] = costs[:, 4 * m + j]
                k = 4 * m + 3
                if not new:
                    orders["joint"] = residual[:, k]
                    orders["direct_cost"] = residual[:, 4 * m]
                mask = raw.argsort(-1).argsort(-1) < 4
                if not new:
                    orders["short"] = np.where(mask, orders["weighted"], np.inf)
                acts = {key: z.argmin(-1) for key, z in orders.items()}
                movement = mv[k].view(96, 32).cpu().numpy()
                limit = movement[ix, base] + 0.02
                allowed = movement[None] <= limit[:, :, None]
                scored = np.where(allowed, orders["paired" if new else "joint"], np.inf)
                best = scored.argmin(-1)
                margin = par["logged" if new else "margin"][k].item()

                def selected(score):
                    return score[np.arange(2)[:, None], ix, base]

                acts["movement"] = best
                acts["switch"] = np.where(
                    selected(scored) - scored.min(-1) > 2 * margin, best, base
                )
                for key, act in acts.items():
                    if key not in names:
                        continue
                    score = orders[key][0]

                    def centered(a):
                        return a - a.mean(1, keepdims=True)

                    def cosine(pred, ref):
                        return (pred * ref).sum(1) / (norm(pred) * norm(ref)).clip(
                            1e-10
                        )

                    signal = centered(orders[key][1] - score)
                    oracle = centered(phys[1] - phys[0])
                    rank = lambda v: centered(v.argsort(-1).argsort(-1))
                    sup = np.abs(score - phys[0]).max(1)
                    ex = phys[0, ix, act[0]] - phys[0].min(1)

                    def delta(b):
                        return b - selected(b)[:, :, None]

                    bound = np.abs(delta(orders[key]) - delta(phys)).max((0, 2))
                    ref = phys.argmin(-1)
                    hit_flip = ref[0] != ref[1]
                    av, bv = act
                    mirror = 0.5 * (
                        phys[0, ix, bv]
                        - phys[0, ix, av]
                        + phys[1, ix, av]
                        - phys[1, ix, bv]
                    )
                    pred_delta = delta(orders[key])[0, ix, av]
                    true_delta = delta(phys)[0, ix, av]
                    widths.append(
                        pd.DataFrame(
                            dict(
                                seed=s,
                                model=model,
                                panel=panel,
                                method=key,
                                task=ix,
                                bound=bound,
                                primary_delta=pred_delta,
                                physical_delta=true_delta,
                                reference_flip=hit_flip,
                                mirror_expected=mirror,
                                margin=margin,
                                actual_flip=av != bv,
                                travel_delta=arm[ix, av] - arm[ix, base[0]],
                                eligible=allowed[0, ix, av],
                            )
                        )
                    )
                    diagnostics.append(
                        dict(
                            seed=s,
                            model=model,
                            panel=panel,
                            method=key,
                            maxerr=sup.mean(),
                            spearman=cosine(rank(score), rank(phys[0])).mean(),
                            mirror_cos=cosine(signal, oracle).mean(),
                            mirror_spread=signal.std(1).mean(),
                            true_spread=oracle.std(1).mean(),
                            same_goal_choice=(act[0] == act[1]).mean(),
                            centered_max=np.abs(centered(score - phys[0]))
                            .max(1)
                            .mean(),
                            centered_rmse=np.sqrt(
                                (centered(score - phys[0]) ** 2).mean()
                            ),
                            command=norm(u[ix, act[0]].sum(1)).mean(),
                            coverage=(
                                (sup <= margin).mean() if key == "joint" else np.nan
                            ),
                            margin=margin,
                            excess=(ex - 2 * sup).max(),
                            projection=np.abs(phys[0] - proj[0]).max(1).mean(),
                            predicted_motion_error=np.abs(movement - arm).mean(),
                        )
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
                            beneficial=(diff < 0).mean(),
                            harmful=(diff > 0).mean(),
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
                                available=hit.any(1),
                                reference=phys[0].argmin(1),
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
                                prob[
                                    4 * m
                                    + (
                                        {"joint": 3, "direct_cost": 0}.get(
                                            key, names.index(key)
                                        )
                                    ),
                                    ix,
                                    idx,
                                ]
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
        pd.DataFrame(diagnostics).to_csv(E / "diagnostics.csv", index=False)
    for name, data in [("policy.csv", rows), ("ranks.csv", ranks)]:
        pd.DataFrame(data).to_csv(E / name, index=False)
    pd.concat(widths).to_csv(
        E / "banks.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    pd.concat(choices).to_csv(
        E / "choices.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )


if __name__ == "__main__":
    run(False)
    run(True)
