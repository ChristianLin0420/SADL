"""Exploratory robustness checks. These quantities never enter decide()."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("docs/mh_peira/gate2a3")


def main():
    p = pd.read_csv(ROOT / "planner.csv")
    rows = []
    rng = np.random.default_rng(261215)
    s = rng.integers(0, 10, (10000, 10))
    t = rng.integers(0, 50, (10000, 50))
    for metric in ["success", "xy_error", "angle_error"]:
        matrix = p.pivot(
            index="seed", columns=["arm", "episode"], values=metric
        ).astype(float)
        for c in ["EA", "EW", "ES", "EC", "DA", "DE"]:
            a, b = c
            d = (matrix[a] - matrix[b]).to_numpy() * (1 if metric == "success" else -1)
            assert d.shape == (10, 50) and np.isfinite(d).all()
            means = d[s[:, :, None], t[:, None, :]].mean((1, 2))
            lo, hi = np.quantile(means, [0.025, 0.975])
            rows.append(
                dict(
                    contrast=c,
                    metric=metric,
                    mean=d.mean(),
                    lower=lo,
                    upper=hi,
                    better=int((d > 0).sum()),
                    worse=int((d < 0).sum()),
                    tied=int((d == 0).sum()),
                    tasks_better=int((d.mean(0) > 0).sum()),
                    tasks_worse=int((d.mean(0) < 0).sum()),
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "crossed.csv", index=False)
    x = pd.read_csv(ROOT / "endpoints.csv")
    h = pd.read_csv(ROOT / "curves.csv")
    stats = []
    for seed, g in x.groupby("seed"):
        for metric in [
            "energy",
            "Z_rank",
            "excitation",
            "transmission",
            "Z_agent_error",
            "Z_block_error",
            "Z_rho_full",
            "Z_inv_gain",
            "fork_assignment",
        ]:
            sign = -1 if metric in ["energy", "Z_agent_error", "Z_block_error"] else 1
            stats.append(
                dict(
                    seed=seed,
                    metric=metric,
                    rho=spearmanr(sign * g[metric], g.success).statistic,
                )
            )
    pd.DataFrame(stats).to_csv(ROOT / "associations.csv", index=False)
    rows = []
    for (seed, arm), g in h.groupby(["seed", "arm"]):
        for m in ["agent", "block", "rank"]:
            rows.append(
                dict(
                    seed=seed,
                    arm=arm,
                    factor=m,
                    rho=spearmanr(-g.energy, g[m]).statistic,
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "trajectory_correlations.csv", index=False)


if __name__ == "__main__":
    main()
