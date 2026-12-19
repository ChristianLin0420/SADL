"""Directional residual alignment and anchor-preserving updates."""

import numpy as np
import torch
from .mh_peira import MHPEIRALoss, second_moments
from .budget import contraction
from .residual_projection import full_rank_basis


def sym(a):
    return (a + a.T) / 2


def projector(q):
    return q @ q.T


def spectral(g, k=2):
    e, v = np.linalg.eigh(sym(g))
    return projector(v[:, -k:][:, e[-k:] > 0])


def contrast(j, l, f, v):
    return sym(j.T @ (f - v) @ l) / 2


def robust(g, radius, trace=2):
    """Max <G,M>-radius*||M||_F over contractions with a trace cap."""
    e, v = np.linalg.eigh(sym(g))
    if np.linalg.norm(e.clip(0)) <= radius:
        return np.zeros_like(g)
    if radius == 0:
        return spectral(g, trace)

    def solution(t):
        z = t * e
        if z.clip(0, 1).sum() <= trace:
            return z.clip(0, 1)
        lo, hi = 0, z.max()
        for _ in range(48):
            mid = (lo + hi) / 2
            if (z - mid).clip(0, 1).sum() > trace:
                lo = mid
            else:
                hi = mid
        return (z - hi).clip(0, 1)

    lo, hi = 0, np.sqrt(trace) / radius
    for _ in range(50):
        t = (lo + hi) / 2
        if np.linalg.norm(solution(t)) > t * radius:
            lo = t
        else:
            hi = t
    return (v * solution(hi)) @ v.T


def proposals(j, l, a, f, v, radius):
    g = contrast(j, l, f, v)
    cs, cj = j.T @ v, l.T @ v
    norm = np.linalg.norm

    def budget(m):
        scales = [1, 2 / max(m.trace(), 1e-15)]
        for z in [cs, cj]:
            if norm(m @ z) > 1e-14:
                scales.append(0.1 * norm(z) / norm(m @ z))
        return m * min(scales)

    # Feasible restriction to protected nullspace plus radial contractions.
    q = np.linalg.svd(np.c_[cs, cj], full_matrices=True)[0]
    null = q[:, np.linalg.matrix_rank(np.c_[cs, cj], tol=1e-10) :]
    prior = contraction(j.T @ a, cs, cj, (0.1, 0.1))[0]
    hard = null @ spectral(null.T @ j.T @ f @ j @ null) @ null.T
    options = [budget(m) for m in [robust(g, radius), hard, spectral(g), prior]]
    if null.shape[1]:
        options.append(budget(null @ robust(null.T @ g @ null, radius) @ null.T))
    value = lambda m: np.sum(m * g) - radius * norm(m)
    selected = max(options + [np.zeros_like(g)], key=value)
    return dict(
        spectral=budget(spectral(g)),
        hard=budget(hard),
        budget=budget(prior),
        reverse=spectral(-g),
        raw=selected,
        sham=np.roll(selected, 1, (0, 1)),
    ), value(selected)


def safe(m, *, gap, error, lower, required, anchored):
    """All bounds must have the same units as the quantity they bound."""
    if (
        anchored
        and np.isfinite([gap, error, lower, required]).all()
        and gap > 2 * error
        and lower > max(0.0, required)
    ):
        return m
    return np.zeros_like(m)


def retract(w, anchor):
    """Polar retraction of the free rows after an ambient optimizer proposal."""
    a = anchor.double()
    free = w[..., a.shape[-2] :, :].double()
    free = free - (free @ a.mT) @ a
    d, u = torch.linalg.eigh(free @ free.mT)
    if (d < 1e-12).any():
        raise ArithmeticError("rank lost")
    return torch.cat([a, (u * d.rsqrt().unsqueeze(-2)) @ (u.mT @ free)], -2).to(w.dtype)


def residual(z, q, m):
    x, y = (b.flatten(-3, -2) for b in (z[..., :-1, :], z[..., 1:, :]))
    s, n = second_moments(z, 1)
    r = (q.mT @ x).mT @ m @ (q.mT @ y) / x.shape[-2]
    return s - r - r.mT, n


class MatrixH1(MHPEIRALoss):
    def __init__(self, k, m, steps):
        super().__init__(k, replicas=len(m), total_steps=steps, horizons=(1,))
        self.register_buffer("mask", m)

    def forward(self, z, hist):
        q = full_rank_basis(hist)[0].to(z.dtype)
        s, n = residual(z, q, self.mask)
        return self._forward_full_precision(
            z, update_ema=None, moments_fn=lambda *_: (s, n)
        )["loss"]
