"""Reconstruct every training pair independently and verify it against the EMA update logs."""

import hashlib
from types import SimpleNamespace
import h5py
import numpy as np
import pandas as pd
import torch
from experiments.pusht.data import ROOT, DATA, windows
from .design import OUT, SEEDS, training_state, select, read


def main():
    rows, hist, support = [], [], []
    lengths = np.array(read(ROOT / "data.json")["lengths"])
    ids = read(ROOT / "episodes.json")["splits"]
    with h5py.File(DATA) as f:
        state = training_state(
            SimpleNamespace(ids=ids, file=f, offset=np.r_[0, lengths.cumsum()])
        )
    windows_all = windows(lengths, ids["train"])
    finals = read(OUT / "finals.json")
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(windows_all)
        logs = []
        for arm in "ML":
            key = f"{seed}_{arm}"
            assert hashlib.sha256(order.tobytes()).hexdigest() == finals[key]["order"]
            logs.append(
                torch.load(
                    OUT / key / "last.pt", map_location="cpu", weights_only=False
                )["logs"][:2509]
            )
        counts = np.zeros((2, 2, 3, 512), dtype=np.int64)
        sums = np.zeros((2, 2, 3))
        ns = []
        for i in range(2509):
            start = order[256 * i : 256 * (i + 1)]
            ix, mag = select(state[start[:, None] + np.arange(0, 40, 5)], seed, i)
            n = len(ix[0])
            ns.append(n)
            support.append(
                dict(seed=seed, step=i + 1, candidates=1536, kept=n, discarded=1536 - n)
            )
            for j in range(2):
                x = mag[j][ix[j]]
                m = logs[j][i]
                assert m["n"] == m["pairs_h1"] == n
                moment = np.array([x.sum(0), (x * x).sum(0)])
                np.testing.assert_allclose(
                    moment, np.array([m["sum"], m["sq"]]), atol=1e-9, rtol=1e-10
                )
                sums[j] += moment
                for matched, vals in enumerate([mag[j], x]):
                    for k, bin_ix in enumerate((vals // 2).astype(int).T):
                        counts[j, matched, k] += np.bincount(bin_ix, minlength=512)
        np.testing.assert_array_equal(counts[0, 1], counts[1, 1])
        avg = sums[:, 0] / sum(ns)
        sd = np.sqrt((sums[:, 1] / sum(ns) - avg**2).mean(0))
        for k, factor in enumerate(["pusher_px", "block_px", "angle_deg"]):
            rows.append(
                dict(
                    seed=seed,
                    factor=factor,
                    minimum=min(ns),
                    kept=sum(ns),
                    available=2509 * 1536,
                    mean_M=avg[0, k],
                    mean_L=avg[1, k],
                    pooled_sd=sd[k],
                    smd=(avg[0, k] - avg[1, k]) / sd[k],
                )
            )
            for j, arm in enumerate("ML"):
                for matched in [0, 1]:
                    bins = counts[j, matched, k]
                    for b in np.flatnonzero(bins):
                        hist.append(
                            dict(
                                seed=seed,
                                arm=arm,
                                factor=factor,
                                matched=matched,
                                left=2 * b,
                                count=bins[b],
                            )
                        )
        print("paired", seed, sum(ns), min(ns), flush=True)
    for name, records in [
        ("balance", rows),
        ("histograms", hist),
        ("support", support),
    ]:
        pd.DataFrame(records).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
