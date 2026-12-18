"""Paired physical endpoints. Evaluation only, no physical signal used by the learner."""

import numpy as np
import pandas as pd
import sys, json
from experiments.use.replay import tasks, distance
from experiments.response.eval import predict, response, decoder
from experiments.use.env import sample, advance
from .screen import E, OLD, digest


def natural(s, r):
    d = sample(s, "scarce", r, 93, 32)
    g = np.random.default_rng(s + 94000000)
    ix = g.choice(4096, 96, replace=False)
    x = d["observations"][:, :-1].reshape(-1, 32)[ix]
    state = d["states"][:, :-1].reshape(-1, 8)[ix].astype(float)
    a = g.uniform(-np.pi, np.pi, len(x))
    goal = state.copy()
    goal[:, 2:4] += 0.5 * np.c_[np.cos(a), np.sin(a)]
    y = goal @ d["mixing"].T + 0.05 * g.normal(size=x.shape)
    u = g.normal(size=(96, 32, 5, 2))
    out = np.repeat(state[:, None], 32, axis=1)
    for j in range(5):
        out = advance(out, u[:, :, j], r, g.normal(size=(96, 1, 8)), "scarce")
    return x, u, y, distance(out[:, :, 2:4], goal[:, 2:4])


def score(w, x, u, g, direct=False, blank=False):
    W = w["encoder"].T
    z = x @ W
    now = np.repeat((z * 0 if blank else z)[:, None], 32, 1)
    start = now
    path = [start]
    for j in range(5):
        now = predict(w, now, u[:, :, j])
        path.append(now - start)
    raw = distance(now, g @ W)
    if "cost" not in w:
        return raw, raw, None, None
    d = (g - x) @ W
    p = w["cost"]
    i, j = np.triu_indices(d.shape[-1])
    a = np.c_[d[:, i] * d[:, j], np.ones(len(d))]
    q = np.concatenate(path, -1)
    n = q.shape[-1]
    b = n + a.shape[-1]
    h = q @ p[:n] + (a @ p[n:b])[:, None]
    v = (d @ p[b + 1 :])[:, None]
    if direct:
        plus = np.tanh(h + v) @ p[b]
        minus = np.tanh(h - v) @ p[b]
        e, odd = (plus + minus) / 2, (minus - plus) / 2
    else:
        t = np.tanh(h)
        e = t @ p[b]
        odd = (t * v).sum(-1)
    return e - odd, raw, e, odd


def analyze(folder):
    frozen = folder == "frozen"
    if frozen:
        src = OLD / "models" / "scarce_11000_grid"
        case, first = "scarce", 11000
        methods = ["C10D", "C10S", "H10D", "H10S"]
        weights = {
            m: dict(
                **dict(np.load(src / (m[:3] + ".npz"))),
                **dict(np.load(E / (m + ".npz"))),
            )
            for m in methods
        }
    else:
        src = E / "models" / folder
        receipt = json.loads((src / "receipt.json").read_text())
        case, first = receipt["case"], receipt["seeds"][0]
        methods = [v[0] for row in receipt["groups"] for v in row]
        weights = {m: dict(np.load(src / (m + ".npz"))) for m in methods}
    info = {
        m: json.loads((src / ((m[:3] if frozen else m) + ".json")).read_text())
        for m in methods
    }
    ft = dict(np.load((OLD if frozen else E) / f"{case}_{first}.npz"))
    rows = []
    goals = []
    curves = []
    bank = []
    details = []
    idx = np.arange(96)
    for i, r in enumerate(ft["radius"]):
        s = first + i
        x, state, gs, goal, u, y, M, _ = tasks(s, case, r)
        physical = np.stack([distance(y[:, :, 2:4], g[:, 2:4]) for g in gs])
        best = physical.min(2)
        fit = sample(s, case, r, 2, 12)
        test = sample(s, case, r, 1, 12)
        active = bool(ft["active"][i])
        bank.append(dict(seed=s, bank=digest(state, x, goal, u), evaluation=digest(y)))
        if case == "scarce":
            xx, uu, gg, dd = natural(s, r)
        goalrow = dict(
            seed=s,
            goal=idx,
            best=best[0],
            mirror=best[1],
            ties=np.ptp(physical[0], 1) < 1e-8,
        )
        for m in methods:
            w = {a: v[i].astype(float) for a, v in weights[m].items()}
            W = w["encoder"].T
            direct = m.endswith("D")
            B, _ = decoder(fit, W)
            scores, raw, e, b = score(w, x, u, goal[0], direct)
            rev = score(w, x, u, goal[1], direct)
            if not active:
                scores = raw
            assert np.isfinite(scores).all()
            ranking = np.argsort(scores, axis=1, kind="stable")
            c = ranking[:, 0]
            other = rev[0 if active else 1].argmin(1)
            order = np.take_along_axis(physical[0], ranking, axis=1)
            reg = order[:, 0] - best[0]
            mirror = physical[1, idx, other] - best[1]
            swapped = 0.5 * (
                physical[0, idx, other] + physical[1, idx, c] - best.sum(0)
            )
            correct = 0.5 * (reg + mirror)
            P = (correct + swapped) / 2
            credit = (swapped - correct) / 2
            assert np.allclose(P - credit, correct)
            armcost = np.linalg.norm(y[idx, c, :2] - state[:, :2], axis=1)
            for key, v in dict(
                action=c,
                opposite=other,
                regret=reg,
                pair=P,
                credit=credit,
                movement=armcost,
            ).items():
                goalrow[m + "_" + key] = v
            log = info[m]
            item = dict(
                seed=s,
                case=case,
                method=m,
                active=active,
                **log["metrics"][i],
                **response(w, W, B, test, case),
                regret=reg.mean(),
                contact_regret=reg[:32].mean(),
                near=reg[32:64].mean(),
                far=reg[64:].mean(),
                raw=(physical[0, idx, raw.argmin(1)] - best[0]).mean(),
                success=(order[:, 0] <= 0.2).mean(),
                ties=(np.ptp(physical[0], 1) < 1e-8).mean(),
                movement=armcost.mean(),
                paired=correct.mean(),
                cost=P.mean(),
                credit=credit.mean(),
                benefit=2 * credit.mean(),
                params=sum(v.size for v in w.values()),
                batch_seconds=log["seconds"] if not frozen else None,
                steps=log["steps"],
                peak_mb=log["peak"] if not frozen else None,
            )
            item["failed"] = int(item["reject"] >= 0.05 or item["held"] > 0.03)
            for k in [1, 4, 8, 16, 32]:
                item[f"top{k}"] = (order[:, :k].min(1) <= 0.2).mean()
            item["feasible_success"] = (
                item["success"] / item["top32"] if item["top32"] else np.nan
            )
            item["best_rank"] = (
                np.argmax(order <= best[0, :, None] + 1e-9, axis=1).mean() + 1
            )
            if case == "scarce":
                nc = score(w, xx, uu, gg, direct)[0 if active else 1].argmin(1)
                item.update(
                    natural=(dd[idx, nc] - dd.min(1)).mean(),
                    natural_hit=(dd[idx, nc] <= 0.2).mean(),
                    natural_ties=(np.ptp(dd, 1) < 1e-8).mean(),
                )
                if e is not None and active:
                    cmd = score(w, x, u, goal[0], direct, True)[0].argmin(1)
                    item["blank"] = (physical[0, idx, cmd] - best[0]).mean()
                    item["even_only"] = (physical[0, idx, e.argmin(1)] - best[0]).mean()
                    item["odd_only"] = (physical[0, idx, b.argmax(1)] - best[0]).mean()
                    if folder.endswith("dev") and m in ("CS", "HS", "CD"):
                        td = np.stack(
                            [
                                distance(
                                    y[:, :, 2:4],
                                    state[:, 2:4]
                                    + sign * (gs[0, :, 2:4] - state[:, 2:4]),
                                )
                                for sign in [1, -1]
                            ]
                        )
                        details.append(
                            dict(
                                seed=s,
                                method=m,
                                even=e,
                                odd=b,
                                true_even=td.mean(0) - 0.5,
                                true_odd=(td[1] - td[0]) / 2,
                            )
                        )
            if not frozen:
                for step, v in receipt["prefix"] + [
                    [150 + t, a] for t, a in log["curves"]
                ]:
                    curves.append(
                        dict(method=m, seed=s, step=step, arm=v[i][0], obj=v[i][1])
                    )
            rows.append(item)
        goals.append(pd.DataFrame(goalrow))
    df = pd.DataFrame(rows)
    df.to_csv(E / (folder + ".csv"), index=False)
    pd.concat(goals).to_csv(E / (folder + "_goals.csv.gz"), index=False)
    pd.DataFrame(bank).to_csv(E / (folder + "_banks.csv"), index=False)
    if curves:
        pd.DataFrame(curves).to_csv(E / (folder + "_curves.csv"), index=False)
    if details:
        np.savez_compressed(
            E / "components.npz",
            **{k: np.stack([d[k] for d in details]) for k in details[0]},
        )
    print(
        folder,
        df.groupby("method")[["arm", "obj", "regret", "success", "movement", "failed"]]
        .mean()
        .round(5)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        analyze(folder)
