"""Training-only estimator of variation in the effects of randomized commands."""

import numpy as np


def sym(x):
    return (x + x.swapaxes(-2, -1)) / 2


def subspace(x, a):
    """Four quiet modes in an eight-dimensional signal span, Euclidean geometry."""
    v = x.reshape(-1, x.shape[-1]).astype(float)
    p = np.linalg.eigh(np.cov(v.T))[1][:, -8:]
    z = x.astype(float) @ p
    design = np.concatenate([z[:, :-1], a], -1).reshape(-1, 8 + a.shape[-1])
    t = z[:, 1:].reshape(-1, 8)
    r = t - design @ np.linalg.lstsq(design, t, rcond=None)[0]
    return p @ np.linalg.eigh(r.T @ r)[1][:, :4]


def response(y, a):
    x = a.reshape(-1, a.shape[-1])
    return np.linalg.lstsq(x, y.reshape(-1, y.shape[-1]), rcond=None)[0]


def estimate(x, a, V, shifts=39):
    if len(x) < 3 * (shifts + 1) or x.shape[1] != a.shape[1] + 1:
        raise ValueError(
            "need three episode groups larger than shift count and one final frame"
        )
    y = np.diff(x.astype(float) @ V, axis=1)
    a = a.astype(float)
    groups = np.array_split(np.arange(len(y)), 3)
    ds = [response(y[g], a[g]) for g in groups]
    out = 0
    for i, g in enumerate(groups):
        w = (np.square(a[g]).sum(-1) - a.shape[-1]) / 2
        left, right = [y[g] - a[g] @ ds[j % 3] for j in [i + 1, i + 2]]
        prod = (left[..., None] * right[..., None, :]).reshape(w.size, -1)
        weights = np.stack([np.roll(w, j, 0).reshape(-1) for j in range(shifts + 1)])
        out = out + weights @ prod
    return sym(out.reshape(-1, V.shape[1], V.shape[1])) / (a.shape[0] * a.shape[1])


def decompose(V, G):
    eig, vec = np.linalg.eigh(G)
    U = V @ vec[0, :, -2:]
    lam = eig[0, -2]
    cutoff = max(0.0, np.quantile(eig[1:, -2], 0.95))
    return U, lam, cutoff


def overlap(U, V):
    return float(np.linalg.norm(U.T @ V) ** 2 / 2)


def augmented(S, N, U, weight=0.1):
    P = U @ U.mT
    return S + weight * (P @ N @ P)
