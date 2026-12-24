"""Conditional action moments. All operator estimates are in input coordinates."""

import numpy as np
import torch


def moments(x, y, a):
    """Sample covariance, with rows as sampling units. Caller supplies folds."""
    n, m = x.shape
    if n < 2 or len(y) != n or len(a) != n:
        raise ValueError("need at least two paired samples")
    z = (y[:, :, None] * a[:, None, :]).reshape(n, -1)
    z -= z.mean(0)
    xx = (x[:, :, None] * x[:, None, :]).reshape(n, -1)
    return (z.T @ xx / (n - 1)).reshape(-1, m, m), z.T @ x / (n - 1)


def operator(t, u):
    b = (t @ u).sum(0)
    return (b + b.T) / 2


def plane(h, rank=2):
    d, q = np.linalg.eigh(h)
    return q[:, -rank:], d[-rank] - d[-rank - 1]


def energy(w, h):
    """Trace of missed information. Fail if the row Gram system is singular."""
    v = w.double()
    b = v @ h.double() @ v.mT
    tr = lambda a: a.diagonal(dim1=-2, dim2=-1).sum(-1)
    return (tr(h.double()) - tr(torch.linalg.solve(v @ v.mT, b))).to(w.dtype)


def residual_fold(data):
    x = data["observations"].astype(float)
    x0 = x[:, :-1].reshape(-1, 32)
    c, v = np.linalg.eigh(x0.T @ x0 / len(x0))
    b = v[:, -8:]
    w = b / np.sqrt(c[-8:])
    a = data["actions"].reshape(-1, 2)
    beta = np.linalg.lstsq(np.c_[x0 @ w, a], x[:, 1:].reshape(-1, 32) @ b, rcond=None)[
        0
    ]
    return w, b, beta


def inputs(d, fit):
    w, b, beta = fit
    x = d["observations"].astype(float)
    a = d["actions"].reshape(-1, 2)
    z = x[:, :-1].reshape(-1, 32) @ w
    response = x[:, 1:].reshape(-1, 32) @ b - np.c_[z, a] @ beta
    return z, response, a
