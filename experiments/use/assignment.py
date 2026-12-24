"""Diagnostic identity for mirrored goals. Compare correct assignment with random assignment."""

import pandas as pd
import numpy as np
from .targets import ROOT as E
from .replay import tasks, distance
from .report import ci


def main():
    rows = []
    for phase, first in [("grid", 11000), ("cal", 11100)]:
        name = f"scarce_{first}_{phase}"
        goals = pd.read_csv(E / (name + "_goals.csv.gz"))
        ft = np.load(E / f"scarce_{first}.npz")
        for s, g in goals.groupby("seed"):
            _, _, gs, _, _, y, _, _ = tasks(s, "scarce", ft["radius"][s - first])
            dist = np.stack([distance(y[:, :, 2:4], goal[:, 2:4]) for goal in gs])
            best = dist.min(2)
            for m in ["C00", "C01", "C10", "C11", "H00", "H10", "H01", "H11", "H1"]:
                choices = g[[m + "_id", m + "_opp"]].values.T
                matched = (
                    np.stack([dist[j, np.arange(96), choices[j]] for j in range(2)])
                    - best
                )
                swapped = (
                    np.stack([dist[j, np.arange(96), choices[1 - j]] for j in range(2)])
                    - best
                )
                np.testing.assert_allclose(matched[0], g[m + "_regret"], atol=1e-9)
                np.testing.assert_allclose(
                    (swapped - matched).mean(0), g[m + "_value"], atol=1e-9
                )
                rows.append(
                    dict(
                        phase=phase,
                        method=m,
                        seed=s,
                        correct=matched.mean(),
                        opposite=swapped.mean(),
                        pair_cost=(swapped.mean() + matched.mean()) / 2,
                        assignment_credit=(swapped.mean() - matched.mean()) / 2,
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(E / "assignment.csv", index=False)
    df = d[d.phase == "cal"]
    records = []
    for metric in ("correct", "pair_cost", "assignment_credit"):
        v = df.pivot(index="seed", columns="method", values=metric)
        for b in ["H1", "C00", "H11", "C10"]:
            records.append(dict(metric=metric, reference=b, **ci(v.C11 - v[b])))
    pd.DataFrame(records).to_csv(E / "decomposition.csv", index=False)
    print(pd.DataFrame(records).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
