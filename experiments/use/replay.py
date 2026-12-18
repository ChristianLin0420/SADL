"""Cloned futures for causal, noisy and hindsight references. No training."""

import numpy as np
import pandas as pd
from .env import sample, advance
from .targets import ROOT, make
from experiments.response.eval import ROOT as OLD, predict
from experiments.allocation.audit import moments


def tasks(s, case, r, offset=67):
    rng = np.random.default_rng(s + offset * 1000000 + 1000000)
    d = sample(s, case, r, offset, 32)
    states = d["states"].reshape(-1, 8)
    gap = np.linalg.norm(states[:, :2] - states[:, 2:4], axis=1) - (r or 0.35)
    indices = []
    for group in (gap < 0, (gap >= 0) & (gap < 0.25), gap >= 0.25):
        pool = np.flatnonzero(group)
        indices.extend(rng.choice(pool, 32, replace=len(pool) < 32))
    x = d["observations"].reshape(-1, 32)[indices]
    start = states[indices].astype(float)
    angle = rng.uniform(-np.pi, np.pi, 96)
    delta = 0.5 * np.c_[np.cos(angle), np.sin(angle)]
    gs = np.stack([start, start])
    gs[:, :, 2:4] += np.array([1, -1])[:, None, None] * delta
    goal = gs @ d["mixing"].T + 0.05 * rng.normal(size=x.shape)
    u = rng.normal(size=(96, 32, 5, 2))

    def paths(gen, n):
        y = np.repeat(start[None, :, None, :], 32, axis=2)
        for j in range(5):
            y = advance(y, u[None, :, :, j], r, gen.normal(size=(n, 96, 1, 8)), case)
        return y

    y = paths(rng, 1)[0]
    return x, start, gs, goal, u, y, d["mixing"], paths


def commands(w, x, u):
    z = np.repeat((x @ w["encoder"].T)[:, None], 32, 1)
    for j in range(5):
        z = predict(w, z, u[:, :, j])
    return z


def distance(y, goal):
    return np.linalg.norm(y - goal[:, None], axis=-1)


def capacity(s, r):
    data = sample(s, "scarce", r, 1, 12)
    C = moments(data, 12)[1]
    h = C[:32, 32:36] / np.sqrt(np.diag(C)[32:36])
    Q = h.T @ np.linalg.solve(C[:32, :32], h)
    t = np.linspace(0, 4, 4001)
    f = np.sqrt(np.c_[t, t, np.ones((len(t), 2))])
    B = np.linalg.eigvalsh(f[:, :, None] * Q * f[:, None, :])[:, 1:].sum(1) / 2
    return np.min(B - 0.97 * t), B, t


def audit(case):
    old = pd.read_csv(OLD / f"confirm_{case}.csv")
    models = ["H1", "KeepC", "RC"] + (["HeadH", "HeadC"] if case == "scarce" else [])
    weights = {
        m: dict(np.load(OLD / "raw" / "confirm" / case / (m + ".npz"))) for m in models
    }
    records = []
    for j, s in enumerate(range(9400, 9432)):
        r = old[old.seed == s].radius.iloc[0]
        _, features = make(s, case)
        x, start, gs, goal, u, y, M, paths = tasks(s, case, r)
        realized = distance(y[:, :, 2:4], gs[0, :, 2:4])
        yy = paths(np.random.default_rng(s + 90100000), 32)
        distances = np.linalg.norm(
            yy[:, :, :, 2:4] - gs[0, None, :, None, 2:4], axis=-1
        )
        index = np.arange(96)
        for m in models:
            w = {k: v[j].astype(float) for k, v in weights[m].items()}
            W = w["encoder"].T
            real = y @ M.T @ W
            pred = commands(w, x, u)
            samples = yy @ M.T @ W
            # Ensemble score uses two fold-specific decoders in one common distance.
            C = features["mean"]
            D = np.linalg.solve(
                W.T @ C @ W + 0.001 * np.eye(W.shape[1]),
                W.T @ C @ np.c_[features["full0"], features["full1"]],
            )
            for metric, B in [("whole", np.eye(W.shape[1])), ("target", D)]:
                g = goal[0] @ W @ B
                scores = {
                    "trained": distance(pred @ B, g),
                    "expected_code": distance(samples.mean(0) @ B, g),
                    "expected_cost": np.linalg.norm(
                        samples @ B - g[None, :, None], axis=-1
                    ).mean(0),
                    "realized": distance(real @ B, g),
                    "physical_expected": distances.mean(0),
                    "physical_realized": realized,
                }
                for stage, cost in scores.items():
                    choice = cost.argmin(1)
                    regret = realized[index, choice] - realized.min(1)
                    if stage == "trained" and metric == "whole":
                        ref = old[(old.seed == s) & (old.method == m)].regret.iloc[0]
                        assert abs(ref - regret.mean()) < 1e-6
                    records.append(
                        dict(
                            seed=s,
                            case=case,
                            method=m,
                            metric=metric,
                            stage=stage,
                            regret=regret.mean(),
                            hit=regret[:32].mean(),
                            near=regret[32:64].mean(),
                            far=regret[64:].mean(),
                            success=(realized[index, choice] <= 0.2).mean(),
                            active=features["active"],
                        )
                    )
    pd.DataFrame(records).to_csv(ROOT / ("paths_" + case + ".csv"), index=False)


if __name__ == "__main__":
    import sys

    audit(sys.argv[1])
