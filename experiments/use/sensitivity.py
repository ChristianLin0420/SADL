"""Supplementary natural-frequency evaluation and centering-bias diagnostics."""

import numpy as np
import pandas as pd
from mh_peira_svreg.shared_target import Targets
from .targets import ROOT as E
from .env import advance, sample
from .replay import commands, distance


def main():
    ft = np.load(E / "scarce_11100.npz")
    folder = E / "models" / "scarce_11100_cal"
    methods = ["H1", "C00", "C11", "H11", "H00", "C10"]
    models = {m: dict(np.load(folder / (m + ".npz"))) for m in methods}
    rows = []
    bias = []
    for i, r in enumerate(ft["radius"]):
        s = 11100 + i
        d = sample(s, "scarce", r, 93, 32)
        rng = np.random.default_rng(s + 94000000)
        idx = rng.choice(32 * 128, 96, replace=False)
        x = d["observations"][:, :-1].reshape(-1, 32)[idx]
        start = d["states"][:, :-1].reshape(-1, 8)[idx].astype(float)
        g = start.copy()
        theta = rng.uniform(-np.pi, np.pi, len(x))
        g[:, 2:4] += 0.5 * np.c_[np.cos(theta), np.sin(theta)]
        goal = g @ d["mixing"].T + 0.05 * rng.normal(size=x.shape)
        u = rng.normal(size=(96, 32, 5, 2))
        y = np.repeat(start[:, None], 32, 1)
        for j in range(5):
            y = advance(y, u[:, :, j], r, rng.normal(size=(96, 1, 8)), "scarce")
        e = distance(y[:, :, 2:4], g[:, 2:4])
        for name, w in models.items():
            p = {k: v[i].astype(float) for k, v in w.items()}
            choice = distance(commands(p, x, u), goal @ p["encoder"].T).argmin(1)
            dist = e[np.arange(96), choice]
            rows.append(
                dict(
                    method=name,
                    seed=s,
                    contact=d["contacts"].ravel()[idx].mean(),
                    regret=(dist - e.min(1)).mean(),
                    success=(dist <= 0.2).mean(),
                    ties=(np.ptp(e, 1) < 1e-8).mean(),
                    coverage=(e.min(1) <= 0.2).mean(),
                )
            )
        est = Targets(sample(s, "scarce", r, 80, 64), s)
        ref = sample(s, "scarce", r, 95, 128)
        _, _, _, phi = est.features(ref)
        delta = np.linalg.norm(phi.mean(0) - est.center)
        X = ref["observations"].astype(float) @ est.U
        a = ref["actions"][:, 1:-4].reshape(-1, 2).astype(float)
        source = X[:, 1:-5].reshape(-1, 8)
        for h in (1, 5):
            residual = (
                X[:, 1 + h : 124 + h].reshape(-1, 8)
                - source
                - np.c_[source, a] @ est.coefs[h]
            ) @ est.std
            bias.append(
                dict(
                    seed=s,
                    h=h,
                    center_error=delta,
                    bias_proxy=delta * np.linalg.norm(residual.T @ a / len(a)),
                )
            )
    for name, r in [("natural", rows), ("centering", bias)]:
        frame = pd.DataFrame(r)
        frame.to_csv(E / (name + ".csv"), index=False)
        print(
            frame.groupby("method" if name == "natural" else "h")
            .mean()
            .round(6)
            .to_string()
        )


if __name__ == "__main__":
    main()
