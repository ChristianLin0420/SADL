"""Descriptive audit. No model fitting or simulator calls."""

from pathlib import Path
import numpy as np
import csv

folder = Path("docs/mh_peira/conditional/feedback")
rows = []
for split in ["fit", "pilot", "fresh"]:
    f = np.load(folder / (split + "_hits.npz"))
    w = f["hits"].any(-1)
    assert w.shape[1:] == (2, 16)
    n = len(w)
    direct = w[:, [0, 1], [0, 1]].mean(axis=1)
    swap = w[:, [0, 1], [1, 0]].mean(axis=1)
    conflict = w.any(2).all(1) & ~w.all(1).any(1)
    exclusive = w & ~w[:, ::-1]
    reversal = exclusive.any(2).all(1)
    assert (reversal | ~conflict).all()
    oracle = np.maximum(direct, swap)
    diff = swap - direct
    assert np.allclose(oracle - direct, diff.clip(min=0))
    # Each of the two actions can be used exactly once. This oracle uses labels.
    rng = np.random.default_rng(3921)
    gains = diff.clip(min=0)
    boot = gains[rng.integers(n, size=(10000, n))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    rows.append(
        dict(
            split=split,
            roots=n,
            strict_conflicts=conflict.sum(),
            multiple_winners_in_conflicts=(w[conflict].sum(2) > 1).any(1).sum(),
            preference_reversals=reversal.sum(),
            reversals_with_common_winner=(reversal & ~conflict).sum(),
            swap_helps=(diff > 0).sum(),
            swap_hurts=(diff < 0).sum(),
            swap_ties=(diff == 0).sum(),
            helpful_swap_in_conflicts=((diff > 0) & conflict).sum(),
            original=direct.mean(),
            always_swap=swap.mean(),
            assignment_oracle=oracle.mean(),
            oracle_gain=gains.mean(),
            gain_lo=lo,
            gain_hi=hi,
        )
    )
with (folder / "assignment_audit.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
