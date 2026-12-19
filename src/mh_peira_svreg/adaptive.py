"""Observable incumbent estimates and discrete response world model."""

import numpy as np
from scipy.special import expit
from .isolation import subspace


def polar(x):
    u, d, v = np.linalg.svd(x, full_matrices=False)
    if d[-1] < 1e-10:
        raise ValueError("rank loss")
    return u @ v


def teacher(obs, a):
    # Restrict the response to low innovation modes, then trim large action residuals.
    q = subspace(obs, a)
    z = obs.astype(float) @ q
    x = z[:, :-1].reshape(-1, 4)
    y = z[:, 1:].reshape(-1, 4)
    u = a.astype(float).reshape(-1, 2)
    h = np.c_[x, u]
    b = np.linalg.lstsq(h, y, rcond=None)[0]
    for _ in range(4):
        r = np.linalg.norm(y - h @ b, axis=1)
        w = np.minimum(1, (1.5 * np.median(r) / np.maximum(r, 1.0e-8)) ** 4)
        b = np.linalg.solve(h.T @ (w[:, None] * h), h.T @ (w[:, None] * y))
    return q, q @ b[-2:].T


def features(z):
    i, j = np.triu_indices(z.shape[-1])
    return np.concatenate([z[..., :1] * 0 + 1, z, z[..., i] * z[..., j]], axis=-1)


def fit_switch(obs, actions, w):
    """Two regressions share drift. Fit the hidden response by soft assignment."""
    k = len(w)
    z = obs.astype(float) @ polar(w).T
    x = z[:, :-1].reshape(-1, k)
    y = z[:, 1:].reshape(-1, k)
    a = actions.reshape(-1, 2).astype(float)
    h = np.c_[x, a]
    d = np.linalg.lstsq(h, y, rcond=None)[0]
    err = y - h @ d
    scale = np.median(np.abs(err), 0).clip(0.01) / 0.67449
    r2 = np.sum((err / scale) ** 2, axis=1)
    r = expit(r2 - 5 * k)
    f = features(x)
    b = np.zeros(f.shape[1])
    b[0] = -3
    for i in range(12):
        av = a * r[:, None]
        m = h.T @ av
        gram = np.block([[h.T @ h, m], [m.T, a.T @ av]])
        reg = np.linalg.solve(gram + 1e-5 * np.eye(k + 4), np.r_[h.T @ y, av.T @ y])
        e0 = y - h @ reg[:-2]
        e1 = e0 - a @ reg[-2:]
        var = np.mean((1 - r[:, None]) * e0**2 + r[:, None] * e1**2, 0).clip(0.0001)
        prob = expit(f @ b)
        hess = f.T @ ((prob * (1 - prob))[:, None] * f) + 0.03 * np.eye(len(b))
        b += np.linalg.solve(hess, f.T @ (r - prob) - 0.03 * b)
        r = expit(f @ b + 0.5 * np.sum((e0**2 - e1**2) / var, 1))
    q = np.linalg.svd(reg[-2:], full_matrices=False)[2]
    return dict(
        w=polar(w), reg=reg, b=b, q=q, mass=r.mean(), gain=np.linalg.norm(reg[-2:])
    )


def branches(par, obs, a, constant=False):
    """Exact enumeration under fitted Bernoulli switches, deterministic branch means."""
    x = obs @ par["w"].T
    n, c, t, _ = a.shape
    z = np.broadcast_to(x[:, None, None], (n, c, 1, x.shape[-1]))
    p = np.ones(z.shape[:-1])
    for u in a.transpose(2, 0, 1, 3):
        g = np.full_like(p, par["mass"]) if constant else expit(features(z) @ par["b"])
        r = par["reg"]
        base = z @ r[:-4] + (u @ r[-4:-2])[:, :, None]
        z = np.concatenate([base, base + (u @ r[-2:])[:, :, None]], 2)
        p = np.concatenate([p * (1 - g), p * g], 2)
    assert np.max(abs(p.sum(2) - 1)) < 1.0e-9
    return z, p


def score(par, x, goals, end, prob, penalty=0.04):
    w, q = par["w"], par["q"]
    d = end - (x @ w.T)[:, None, None]
    travel = np.linalg.norm(d - (d @ q.T) @ q, axis=-1)
    goal = (goals @ w.T) @ q.T
    costs = np.linalg.norm((end @ q.T)[None] - goal[:, :, None, None], axis=-1)
    return ((costs + penalty * travel) * prob).sum(-1)
