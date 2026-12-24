"""Validation only, one pooled decision across fits per menu."""

from pathlib import Path
import numpy as np, json, sys

seeds = [3072, 3073, 3074]
labels = ["transform", "actors"]
controls = [
    "base",
    "mse",
    "rank",
    "setloss",
    "advantage",
    "visible",
    "fork",
    "score",
    "prior",
]
adapt = ["cpa", "ordinary", "avg", "mgda", "shuffle", "random", "unprotected", "scorer"]
grid = [0, 0.25, 1, 3]


def name(arm, t):
    return arm + "_" + str(t) if t else "base"


def select(root):
    results = {}
    for k in (0, 1):
        vals = {}
        for seed in seeds:
            with np.load(root / "scores" / f"{seed}_{k}_val.npz") as f:
                y = f["y"]
                for a in controls + [name(x, t) for x in adapt for t in grid[1:]]:
                    v = y[np.arange(len(y)), f[a].argmax(1)]
                    vals.setdefault(a, []).append(
                        float((v[:256].mean() + v[256:].mean()) / 2)
                    )
        mean = {a: np.mean(v) for a, v in vals.items()}
        step = {a: max(grid, key=lambda t: mean[name(a, t)]) for a in adapt}
        # Mechanism ablations are excluded from the primary non-CPA comparator.
        alternatives = controls + [
            name(a, step[a]) for a in ["ordinary", "avg", "mgda", "scorer"]
        ]
        best = max(alternatives, key=lambda a: mean[a])
        results[str(k)] = dict(
            best=best, step=step, means=mean, primary=name("cpa", step["cpa"])
        )
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = select(root)
    (root / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
    for k, r in result.items():
        print(k, r["primary"], r["best"], r["step"])
