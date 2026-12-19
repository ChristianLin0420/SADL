"""Eligible command histories and max-min improvement under exact decoder guards."""

import numpy as np
import torch


def center(x):
    return x - x.mean(0)


def white(x):
    u, v = np.linalg.eigh(x.T @ x / len(x))
    return (v / np.sqrt(np.maximum(u, 1e-15)) * (u > u.max() * 1e-10)) @ v.T


def protect(C, rtol=1e-7):
    u, s, _ = np.linalg.svd(C, full_matrices=False)
    cut = u[:, s > s.max() * rtol]
    return np.eye(len(C)) - cut @ cut.T


def history(x, a):
    h = np.lib.stride_tricks.sliding_window_view(a[:, :-1], 10, axis=1).swapaxes(-1, -2)
    return [
        center(z.reshape(len(x) * h.shape[1], -1).astype(float))
        for z in [h, x[:, 10:-1], x[:, 11:]]
    ]


def residuals(h, x, y, p):
    # Refit in the reduced span to handle held-out history covariance.
    v, q = np.linalg.eigh(p)
    z = h @ q[:, v > 0.5]
    return np.split(
        np.c_[x, y] - z @ np.linalg.lstsq(z, np.c_[x, y], rcond=None)[0], 2, axis=1
    )


def level(w, fit, test):
    x, y = fit
    z = x @ w.T
    mu = z.mean(0)
    z = z - mu
    m = y.mean(0)
    D = torch.linalg.solve(
        z.T @ z + 0.001 * len(x) * torch.eye(len(w), device=w.device, dtype=w.dtype),
        z.T @ (y - m),
    )
    return (((test[0] @ w.T - mu) @ D + m - test[1]) ** 2).sum(1).mean()


def guarded_step(w, guard, grad, base, h, d0, r, simple=False):
    """Maximize the minimum standardized gain over d0 in whitened coordinates."""
    from scipy.optimize import minimize
    from .guard_step import residual

    vec = lambda z: z.detach().numpy().ravel()
    scale = r / vec(h.sqrt())
    A = np.stack([vec(g) * scale for g in grad])
    center = vec(d0) / scale
    b = vec(base) * scale
    b = b / max(np.linalg.norm(b), 1e-15)
    if simple:
        x = -A.sum(0)
        x = x / max(np.linalg.norm(x), 1e-15)
        tmp = w.clone().requires_grad_()
        es = guard.errors(tmp.T[None])[0]
        margins = [
            (
                vec(torch.autograd.grad(e, tmp, retain_graph=True)[0]) * scale,
                0.015 - e.item(),
            )
            for e in es
        ] + [(b, 0.0)]
        for _ in range(2):
            for u, k in margins:
                x -= u * max(0, u @ x - k) / max(u @ u, 1e-20)
        x = x / max(1, np.linalg.norm(x))
        return (
            torch.from_numpy(x * scale).view_as(w),
            True,
            float((A @ (center - x)).min()),
            0,
        )
    maps = []
    for fold in guard.folds:
        f = lambda z: residual(fold, z)
        F = f(w).detach().numpy()
        J = (
            torch.autograd.functional.jacobian(f, w, vectorize=True)
            .numpy()
            .reshape(F.size, -1)
            * scale
        )
        maps.append((F, J))

    def constraints(v, jac=False):
        x, t = v[:-1], v[-1]
        result = [
            np.r_[-b, 0] if jac else -b @ x,
            np.r_[-2 * x, 0] if jac else 1 - x @ x,
        ]
        for a in A:
            result.append(np.r_[-a, -1] if jac else a @ (center - x) - t)
        for F, J in maps:
            u, s, y = np.linalg.svd(F + (J @ x).reshape(F.shape), full_matrices=False)
            result.append(
                np.r_[-np.outer(u[:, 0], y[0]).ravel() @ J, 0]
                if jac
                else np.sqrt(0.015) - s[0]
            )
        return np.array(result)

    common = dict(
        method="SLSQP",
        constraints=dict(
            type="ineq", fun=constraints, jac=lambda v: constraints(v, True)
        ),
        options=dict(maxiter=100, ftol=1e-10),
    )
    start = np.r_[np.zeros_like(b), (A @ center).min()]
    first = minimize(
        lambda v: -v[-1], start, jac=lambda v: np.r_[np.zeros_like(b), -1], **common
    )
    best = first.x
    valid = first.success and constraints(best).min() > -1e-8
    if valid:
        second = minimize(
            lambda v: 0.5 * np.sum((v[:-1] - center) ** 2),
            best,
            jac=lambda v: np.r_[v[:-1] - center, 0.0],
            bounds=[(None, None)] * len(b) + [(best[-1] - 1e-7, None)],
            **common
        )
        if second.success and constraints(second.x).min() > -1e-8:
            best = second.x
    return (
        torch.from_numpy(scale * best[:-1]).view_as(w),
        bool(valid),
        float(best[-1]),
        first.nit,
    )
