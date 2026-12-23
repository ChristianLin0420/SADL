"""Exchange the first two equal blocks within matched training strata."""

import numpy as np
from .cache import T


def order(d, ix, seed, path):
    assert path in ("hi", "lo")
    m = round(0.2 * len(ix))
    assert m % 2 == 0
    idx = ix[:m].flatten()
    # Score action predictability using a cross-fitted AR model of action alone.
    a = d.actions(idx).astype("d")
    X = np.c_[a[:, :5].reshape(len(a), -1), np.ones(len(a))]
    Y = a[:, 5:10].mean(1)
    fold = d.ep[idx] % 5
    error = np.empty_like(Y)
    for k in range(5):
        sel = fold != k
        h = X[sel]
        W = np.linalg.solve(h.T @ h + 0.001 * len(h) * np.eye(h.shape[1]), h.T @ Y[sel])
        error[~sel] = Y[~sel] - X[~sel] @ W
    score = np.linalg.norm(error, axis=1)
    s = d.x[idx, :4]
    dist = np.linalg.norm(s[:, :2] - s[:, 2:], axis=1)
    time = (idx - d.start[idx]) / d.l[d.ep[idx]]
    strata = np.c_[np.floor(s / 100), np.floor(5 * time), dist < 80]
    perm = np.lexsort(tuple([score] + list(strata.T)))
    # Match opposite quantiles within each pose/time stratum. Pair the
    # unmatched medians in adjacent strata without discarding any examples.
    cuts = np.flatnonzero(np.any(np.diff(strata[perm], axis=0), axis=1)) + 1
    pairs = []
    leftovers = []
    for group in np.split(perm, cuts):
        count = len(group) // 2
        if count:
            pairs.append(np.stack([group[:count], group[::-1][:count]], 1))
        if len(group) % 2:
            leftovers.append(group[count])
    pairs = np.vstack(pairs + [np.asarray(leftovers, dtype=int).reshape(-1, 2)])
    rank = np.take_along_axis(pairs, np.argsort(score[pairs], 1), 1)
    rank = np.random.default_rng(seed + 2).permutation(rank)
    hi, lo = rank.T
    np.savez(
        T / f"order{seed}_{path}.npz",
        hi=idx[hi],
        lo=idx[lo],
        means=score[rank].mean(0),
        balance=strata[hi].mean(0) - strata[lo].mean(0),
    )
    block = idx[np.r_[hi, lo] if path == "hi" else np.r_[lo, hi]].reshape(m, -1)
    assert np.array_equal(np.sort(block.ravel()), np.sort(idx))
    return np.vstack([block, ix[m:]])
