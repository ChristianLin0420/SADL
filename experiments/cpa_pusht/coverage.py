"""Partition fixed-bank opportunities into filtered, missed and selected hits."""

import numpy as np
import pandas as pd

from .analysis import D, METHODS, choose, load
from .figures import green, blue, red, save, plt


def main():
    truth = load()["success"][:, :32]
    covered = truth.any(1)
    decisions = pd.read_csv(D / "decisions.csv.gz")
    rows = []
    for (s, m, h), g in decisions.groupby(["seed", "method", "head"]):
        g = g.sort_values("task")
        with np.load(D / f"ref_{s}.npz") as ref:
            base = ref["native"][:, :32].argmin(1)
            _, valid = choose(ref["native"][:, :32], ref["move"][:, :32],
                              base, h.startswith("cap_"))
        possible = (truth & valid).any(1)
        selected = truth[np.arange(256), g.choice.to_numpy()].astype(bool)
        assert np.array_equal(possible, g.possible)
        assert np.array_equal(selected, g.success) and np.all(selected <= possible)
        rows.append(dict(seed=s, method=m, head=h, absent=(~covered).sum(),
                         removed=(covered & ~possible).sum(),
                         missed=(possible & ~selected).sum(), hit=selected.sum()))
    x = pd.DataFrame(rows)
    assert (x[["absent", "removed", "missed", "hit"]].sum(axis=1) == 256).all()
    x.to_csv(D.parent / "coverage.csv", index=False)
    z = x.groupby(["method", "head"]).mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10.4, 5.3))
    fig.subplots_adjust(left=.22, bottom=.16, top=.81, right=.97)
    fig.text(.02, .925, "Where the 52 reachable goals were lost", fontsize=16, weight="bold")
    keys = [(m, h) for m in METHODS for h in ["native", "cap_switch"]]
    names = ["Spectral" if m == "spectral" else m for m, _ in keys]
    y = np.arange(10) + np.arange(10) // 2 * .38
    left = np.zeros_like(y)
    for k, name, c in [("hit", "Selected a hit", green), ("missed", "Missed an eligible hit", blue),
                       ("removed", "All hits excluded by cap", red)]:
        width = z.loc[keys, k].to_numpy()
        ax.barh(y, width, left=left, height=.8, color=c, label=name)
        for i, w in enumerate(width):
            if w > 0:
                ax.text(left[i]+w/2, y[i], f"{w:.1f}", ha="center", va="center",
                        fontsize=9, color="white", weight="bold")
        left += width
    ax.set(yticks=y, yticklabels=[n+"   /   "+("native" if i%2==0 else "capped switch")
                                  for i, n in enumerate(names)], xlim=(0,52),
           xlabel="Mean number of starts across ten seeds")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.46, 1.14), ncol=3)
    save(fig, "coverage", "204 of 256 starts had no terminal hit in the 32 candidates. They are excluded only from this chart.")


if __name__ == "__main__":
    main()
