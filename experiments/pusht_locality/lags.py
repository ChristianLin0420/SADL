"""Exact lag counts. Displacements use the 51 monitored active batches per seed."""

from collections import Counter
import hashlib
import h5py
import pandas as pd
import numpy as np
from experiments.pusht.data import ROOT, DATA, windows
from experiments.pusht_replication.design import permutation
from .diagnose import SEEDS, OUT, OLD, read
from .design import indices


def main():
    ids = read(ROOT / "episodes.json")["splits"]["train"]
    lengths = np.array(read(ROOT / "data.json")["lengths"])
    offsets = np.r_[0, lengths.cumsum()]
    starts = windows(lengths, ids)
    records = read(OLD / "finals.json")
    state = np.full((offsets[-1], 4), np.nan)
    with h5py.File(DATA) as f:
        for ep in ids:
            sl = slice(offsets[ep], offsets[ep + 1])
            state[sl] = f["state"][sl, :4]
    counts, rows = [], []
    t = np.arange(7)
    bins = np.array([0, 1, 5, 10, 20, 40, 80, 160, 320, 800])
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(starts)
        assert (
            hashlib.sha256(order.tobytes()).hexdigest() == records[f"{seed}_E"]["order"]
        )
        c = Counter()
        for step in range(2509):
            idx = indices(256, seed, step)
            lag = idx - t
            assert (abs(lag) >= 2).all() and (abs(lag) <= 5).all()
            c.update(dict(zip(*np.unique(lag, return_counts=True))))
            if step % 50:
                continue
            start = order[step * 256 : (step + 1) * 256]
            ep = np.searchsorted(offsets, start, side="right") - 1
            perm = permutation(ep, seed, step)
            source = state[start[:, None] + 5 * t]
            for a, j in [
                ("E", start[:, None] + 5 * (t + 1)),
                ("W", start[:, None] + 5 * idx),
                ("S", start[perm] + 5 * (t + 1)),
            ]:
                diff = state[j] - source
                for factor, d in zip(["agent", "block"], np.split(diff, 2, axis=-1)):
                    vals = np.linalg.norm(d, axis=-1)
                    h = np.histogram(vals, bins=bins)[0]
                    assert h.sum() == 256 * 7
                    rows.extend(
                        dict(
                            seed=seed,
                            arm=a,
                            step=step + 1,
                            factor=factor,
                            left=lo,
                            right=r,
                            count=n,
                        )
                        for lo, r, n in zip(bins, bins[1:], h)
                    )
        assert sum(c.values()) == 2509 * 256 * 7
        counts.extend(
            dict(seed=seed, arm="W", lag=k, count=v) for k, v in sorted(c.items())
        )
        counts.append(dict(seed=seed, arm="E", lag=1, count=sum(c.values())))
    pd.DataFrame(rows).to_csv(OUT / "displacements.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "lags.csv", index=False)


if __name__ == "__main__":
    main()
