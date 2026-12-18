"""Evaluate the saved models under identical commands, prospective goals and noise."""

import argparse
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from experiments.allocation.design import read
from experiments.allocation.audit import moments, score
from .env import sample, advance

ROOT = Path("docs/mh_peira/conditional/response/evidence")


def bank(seed, case, radius):
    # Stratification is evaluation-only. A zero-contact control uses a nominal distance.
    rng = np.random.default_rng(seed + 68000000)
    d = sample(seed, case, radius, 67, 32)
    s = d["states"].reshape(-1, 8)
    gap = np.linalg.norm(s[:, :2] - s[:, 2:4], axis=1) - (radius or 0.35)
    ids = []
    for mask in [gap < 0, (gap >= 0) & (gap < 0.25), gap >= 0.25]:
        pool = np.flatnonzero(mask)
        if not len(pool):
            raise ValueError(("empty stratum", case, seed))
        ids.extend(rng.choice(pool, 32, replace=len(pool) < 32))
    start = s[ids].astype(float)
    x = d["observations"].reshape(-1, 32)[ids]
    goal = start.copy()
    theta = rng.uniform(-np.pi, np.pi, len(ids))
    goal[:, 2:4] += 0.5 * np.c_[np.cos(theta), np.sin(theta)]
    goal_obs = goal @ d["mixing"].T + 0.05 * rng.normal(size=x.shape)
    u = rng.normal(size=(96, 32, 5, 2))
    y = np.repeat(start[:, None], 32, axis=1)
    for j in range(5):
        y = advance(y, u[:, :, j], radius, rng.normal(size=(96, 1, 8)), case)
    dist = np.linalg.norm(y[:, :, 2:4] - goal[:, None, 2:4], axis=2)
    cost = np.linalg.norm(y[:, :, :2] - goal[:, None, :2], axis=2)
    digest = hashlib.sha256()
    for v in (x, u, goal_obs, y):
        digest.update(v.tobytes())
    return x, goal_obs, u, dist, cost, digest.hexdigest(), len(set(ids))


def decoder(fit, W):
    x = fit["observations"].reshape(-1, 32) @ W
    y = fit["states"].reshape(-1, 8)[:, 2:4].astype(float)
    mu = x.mean(0)
    xc = x - mu
    B = np.linalg.solve(xc.T @ xc + 1e-3 * np.diag(xc.var(0)), xc.T @ (y - y.mean(0)))
    return B, y.mean(0) - mu @ B


def predict(w, z, a):
    p = (
        np.tanh(np.concatenate((z, a), axis=-1) @ w["first"].T + w["b1"])
        @ w["second"].T
        + w["b2"]
    )
    if "cross" in w:
        phi = np.tanh(z[..., None] * z[..., None, :]).reshape(*z.shape[:-1], -1)
        J = (phi @ w["cross"]).reshape(*z.shape[:-1], 2, -1)
        p += (a[..., None] * J).sum(-2)
    return p


def response(w, W, B, test, case):
    obs = test["observations"][:, :-1].reshape(-1, 32)
    a = test["actions"].reshape(-1, 2)
    z = obs @ W
    h = test["contacts"].ravel()
    J = np.stack(
        [
            (predict(w, z, a + t) - predict(w, z, a - t)) @ B / 0.02
            for t in np.eye(2) * 0.01
        ],
        1,
    )
    err = ((J - 0.35 * h[:, None, None] * np.eye(2)) ** 2).sum((1, 2)) / 0.245
    amp = J.trace(axis1=1, axis2=2) / 0.7
    out = dict(free=err[~h].mean(), off=amp[~h].mean(), contacts=int(h.sum()))
    if h.any():
        out.update(
            hit=err[h].mean(), on=amp[h].mean(), contrast=amp[h].mean() - amp[~h].mean()
        )
    return out


def evaluate(path, root):
    r = read(path / "receipt.json")
    case = r["case"]
    phase = r["phase"]
    methods = r["methods"]
    weights = {m: dict(np.load(path / (m + ".npz"))) for m in methods}
    data = {m: read(path / (m + ".json")) for m in methods}
    rows, goals = [], []
    for j, s in enumerate(r["seeds"]):
        radius = data["H1"]["metrics"][j]["radius"]
        x, g, u, dist, arm, digest, nuniq = bank(s, case, radius)
        fit = sample(s, case, radius, 2, 12)
        test = sample(s, case, radius, 3 if phase == "confirm" else 1, 12)
        small, old = moments(fit, 12), moments(test, 12)
        if phase == "confirm" and case == "scarce":
            nested = sample(s, case, radius, 69, 256)
            replay = moments(sample(s, case, radius, 70, 256), 256)
            fits = {str(size): moments(nested, size) for size in (12, 64, 256)}
        best = dist.min(1)
        ids = np.arange(len(x))
        goal = dict(
            seed=s,
            case=case,
            phase=phase,
            goal=ids,
            stratum=ids // 32,
            bank=digest,
            unique_starts=nuniq,
            best=best,
            worst=dist.max(1),
            random=dist.mean(1),
            oracle=dist.argmin(1),
        )
        for m in methods:
            t = data[m]
            assert t["start"] == r["initial"]
            w = {k: v[j].astype(float) for k, v in weights[m].items()}
            assert all(np.isfinite(z).all() for z in w.values())
            W = w["encoder"].T
            B, b = decoder(fit, W)
            z = np.repeat((x @ W)[:, None], 32, axis=1)
            for step in range(5):
                z = predict(w, z, u[:, :, step])
            target = g @ W
            choice = np.linalg.norm(z - target[:, None], axis=-1).argmin(1)
            probe = np.linalg.norm((z - target[:, None]) @ B, axis=-1).argmin(1)
            distance = dist[ids, choice]
            regret = distance - best
            assert regret.min() >= 0
            goal[m + "_id"] = choice
            goal[m + "_regret"] = regret
            goal[m + "_arm"] = arm[ids, choice]
            goal[m + "_probe"] = dist[ids, probe] - best
            metrics = t["metrics"][j]
            observed = score(W, small, old)
            assert (
                max(abs(metrics[k] - observed[i]) for i, k in enumerate(["arm", "obj"]))
                < 0.001
            )
            row = dict(
                seed=s,
                case=case,
                phase=phase,
                method=m,
                **metrics,
                **response(w, W, B, test, case),
                regret=regret.mean(),
                distance=distance.mean(),
                success=(distance <= 0.2).mean(),
                coverage=(best <= 0.2).mean(),
                armcost=arm[ids, choice].mean(),
                spread=(dist.max(1) - best).mean(),
                ties=(np.ptp(dist, 1) < 1e-8).mean(),
                random=(dist.mean(1) - best).mean(),
                probe=(dist[ids, probe] - best).mean(),
                agree=(choice == goal["H1_id"]).mean(),
                early=regret[:32].mean(),
                near=regret[32:64].mean(),
                far=regret[64:].mean(),
                steps=t["steps"],
                seconds=t["seconds"],
                eta=t["weight"],
                peak=t["peak_mib"],
                setup=r["estimate_s"] if t["weight"] else 0.0,
                overlap=r["signal"][j]["agreement"],
                stalled=int(metrics.get("reject", 0) >= 0.05),
                rank_cca=r["rank"][j]
            )
            if phase == "confirm" and case == "scarce":
                for name, v in fits.items():
                    row["arm" + name], row["obj" + name], row["noise" + name] = score(
                        W, v, replay
                    )
            rows.append(row)
        goals.append(pd.DataFrame(goal))
    df = pd.DataFrame(rows)
    dest = root / (phase + "_" + case)
    df.to_csv(str(dest) + ".csv", index=False)
    pd.concat(goals).to_csv(
        str(dest) + "_goals.csv.gz", index=False, float_format="%.9g"
    )
    print(
        phase,
        case,
        df.assign(hit=df.get("hit", np.nan)).groupby("method")[
            ["arm", "obj", "hit", "free", "regret", "success", "stalled"]
        ]
        .mean()
        .round(5)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase")
    parser.add_argument("case")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    evaluate(args.root / "raw" / args.phase / args.case, args.root)
