"""Budgeted CPA and response diagnostics. Fit only on observables."""

import numpy as np
from scipy.optimize import minimize
import torch
from .contact_response import quad, ridge


def gain(x, a, residual, query):
    """Conditional gain in excess of the fitted constant response."""
    m, s = x.mean(0), x.std(0).clip(1e-5)
    f = quad((x - m) / s)
    w = ridge((a[:, :, None] * f[:, None]).reshape(len(x), -1), residual)
    return np.stack([quad((query - m) / s) @ b for b in np.split(w, 2)], 2).reshape(
        len(query), 4
    )


def profile_gain(w, fit, test):
    x, a, y = fit
    z = x @ w.T
    mu, sd = z.mean(0), z.std(0, unbiased=False).clamp_min(1e-5)

    def features(v, b):
        f = quad((v @ w.T - mu) / sd)
        return (b[:, :, None] * f[:, None]).flatten(1)

    f = features(x, a)
    u = torch.linalg.solve(
        f.T @ f + 0.001 * len(x) * torch.eye(f.size(1), device=f.device, dtype=f.dtype),
        f.T @ y,
    )
    return (features(*test[:2]) @ u - test[2]).square().sum(1).mean()


def goal_losses(draws, target, goals):
    """draws [head,batch,draw,2], targets [batch,2], goals [batch,2,2]."""
    pred = (draws[:, :, :, None, :] - goals[:, None, :, :]).norm(dim=-1).mean(2)
    true = (target[:, None] - goals).norm(dim=-1)
    err = pred - true
    return err.square().mean(-1), (err[..., 1] - err[..., 0]).square(), pred, true


def sample_weights(strength):
    p = 1 + 3 * np.minimum(strength / max(np.quantile(strength, 0.95), 1e-12), 1.0)
    p = p / p.sum()
    return p, 1 / (len(p) * p)


def contraction(B, cs, cj, caps, tol=1e-4):
    """Minimize residual proxy energy. Return M, normalized dual gap, dual floor.

    Caps are fractions of fitted moment norms. Zero caps are exact null-space
    constraints. The Lagrangian minimizer solves a symmetric Lyapunov equation.
    """
    if (
        min(caps) < 0
        or not np.isfinite(np.r_[B.ravel(), cs.ravel(), cj.ravel(), caps]).all()
    ):
        raise ValueError("invalid moment or budget")
    norm = np.linalg.norm
    if norm(B) < 1e-12:
        return np.zeros((len(B), len(B))), 0.0, 0.0
    B = B / norm(B)
    c = [v / max(norm(v), 1e-15) for v in (cs, cj)]
    zero = np.concatenate([z[:, :0] if a else z for z, a in zip(c, caps)], 1)
    u, s, _ = np.linalg.svd(zero, full_matrices=True)
    q = u[:, (s > 1e-12).sum() :]
    b = q.T @ B
    if not q.shape[1]:
        return np.zeros((len(B), len(B))), 0.0, 1.0
    const = norm(B - q @ b) ** 2
    active = [(q.T @ z, a) for z, a in zip(c, caps) if 0 < a < 1 and norm(q.T @ z) > a]
    if not active:
        return q @ q.T, 0.0, const
    C = [z for z, a in active]
    d = np.array([a for z, a in active])
    A = b @ b.T

    def evaluate(lam, full=False):
        g = A + sum(t * (z @ z.T) for z, t in zip(C, lam))
        w, U = np.linalg.eigh(g)
        den = w[:, None] + w[None, :]
        mat = np.divide(
            2 * (U.T @ A @ U),
            den,
            out=np.zeros_like(A),
            where=den > 1e-13 * max(w.max(), 1.0),
        )
        e, V = np.linalg.eigh(mat)
        Q = U @ V
        m = (Q * e.clip(0, 1)) @ Q.T
        r = np.array([norm(m @ z) ** 2 for z in C]) - d * d
        val = const + norm(b - m @ b) ** 2 + lam @ r
        if not full:
            return -val, -r
        # Convexity gives a conservative dual floor even for a rounded solve:
        # <grad,H-m> >= -sqrt(rank)*||grad||_F over contractions H.
        floor = val - np.sqrt(len(m)) * norm(m @ g + g @ m - 2 * A)
        m *= min(1.0, np.min(d / np.maximum(np.sqrt((r + d * d).clip(0)), 1e-16)))
        return q @ m @ q.T, const + norm(b - m @ b) ** 2 - floor, floor

    for init in (np.ones(len(d)), 0.1 / d, 1 / d**2):
        opt = minimize(
            evaluate,
            init,
            jac=True,
            bounds=[(0, None)] * len(d),
            method="L-BFGS-B",
            options=dict(ftol=1e-15, gtol=1e-11, maxiter=400, maxls=60),
        )
        M, gap, floor = evaluate(opt.x, True)
        if -1e-7 <= gap <= tol and all(
            norm(M @ z) <= a + 1e-6 for z, a in zip(c, caps)
        ):
            return M, gap, floor
    raise ArithmeticError(f"unresolved budget dual gap {gap}")


def amplitude(B, cs, cj, caps):
    """Least-squares decomposition gives a second, more elementary ceiling."""
    c = np.c_[cs, cj]
    w = np.linalg.lstsq(c, B, rcond=1e-12)[0]
    n = np.linalg.norm
    up = n(B - c @ w) + sum(
        a * n(x) * n(y, 2)
        for x, y, a in zip((cs, cj), np.split(w, [cs.shape[1]]), caps)
    )
    return 1 - max(0, 1 - up / max(n(B), 1e-15)) ** 2
