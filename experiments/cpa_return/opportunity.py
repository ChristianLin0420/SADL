"""Descriptive menu audit of existing hits. No model fitting or new evaluation."""

import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/mh_peira/conditional/return"
BANK = ROOT.parent / "CPA-review/Feedback/return"


def describe(name, hits, paired=False):
    """The last index denotes a transform or proposal source within each row."""
    x = np.asarray(hits, dtype=float).reshape(-1, 8)
    assert np.isin(x, [0, 1]).all()
    wins = x.sum(1)
    row = dict(
        panel=name,
        rows=len(x),
        release=x[:, 0].mean(),
        uniform=x.mean(),
        best_fixed=x.mean(0).max(),
        oracle=x.max(1).mean(),
        multiple=(wins >= 2).mean(),
        informative=((wins > 0) & (wins < 8)).mean(),
        reversal_roots=None,
        conflict_roots=None,
        value_of_separate_indices=None,
    )
    if paired:
        y = x.reshape(-1, 2, 8)
        diff = y[:, 0] - y[:, 1]
        conflict = (y.max(2).min(1) == 1) & (y.min(1).max(1) == 0)
        gap = row["oracle"] - y.mean(1).max(1).mean()
        np.testing.assert_allclose(gap, conflict.mean() / 2)
        row.update(
            reversal_roots=int(((diff.min(1) < 0) & (diff.max(1) > 0)).sum()),
            conflict_roots=int(conflict.sum()),
            value_of_separate_indices=gap,
        )
    return row


def main():
    rows = []
    with np.load(OUT / "decisions.npz") as f:
        for tag, q in zip(("fit", "validation", "shift"), np.split(f["q"], [512, 768])):
            own = np.stack((q[:, 0, :8], q[:, 1, 8:]), 1)
            rows.append(describe(tag + "_transform", own, True))
        rows.append(describe("native_transform_3072", f["truth"][0, 300:]))
        rows.append(describe("native_transform_all", f["truth"][:, 300:]))
    for i, tag in enumerate(("shift", "native")):
        with np.load(BANK / f"bank{i}.npz") as f:
            assert f["keys"][0] == "ref"
            rows.append(describe(tag + "_actor_3072", f["y"], i == 0))
    with (OUT / "opportunity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
