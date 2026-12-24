"""Held-out probes and geometry; a constant representation is never 'smooth'."""
import numpy as np
import torch
from scipy.stats import spearmanr

from .mh_peira import second_moments


def heldout_r2(z_fit, y_fit, z_test, y_test, ridge=1e-3):
    x, u = np.asarray(z_fit, dtype=np.float64), np.asarray(z_test, dtype=np.float64)
    y, v = np.asarray(y_fit, dtype=np.float64), np.asarray(y_test, dtype=np.float64)
    mean, scale = x.mean(0), x.std(0).clip(1e-8)
    x, u = (x - mean) / scale, (u - mean) / scale
    y_mean = y.mean(0)
    coef = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ (y - y_mean))
    error = np.square(v - (u @ coef + y_mean)).sum(0)
    total = np.square(v - v.mean(0)).sum(0)
    valid = total > 1e-12
    return float(np.mean(1 - error[valid] / total[valid])) if valid.any() else float("nan")


def effective_rank(z):
    z = np.asarray(z, dtype=np.float64)
    values = np.linalg.eigvalsh(np.cov(z, rowvar=False)).clip(0)
    if values.sum() < 1e-20:
        return 0.
    p = values / values.sum()
    return float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))


def jaggedness(z, window=9):
    z = np.asarray(z)
    if len(z) <= window:
        return float("nan")
    smooth = np.lib.stride_tricks.sliding_window_view(z, window, axis=0).mean(-1)
    half = window // 2
    centered = z[half:-half]
    den = np.linalg.norm(np.diff(smooth, axis=0), axis=-1).sum()
    return float(np.linalg.norm(np.diff(centered, axis=0), axis=-1).sum() / den) if den > 1e-12 else float("nan")


def distance_correlation(z, state, seed=0):
    rng = np.random.default_rng(seed)
    i, j = rng.integers(len(z), size=(2, 2048))
    d = np.linalg.norm(z[i] - z[j], axis=-1)
    s = np.linalg.norm(state[i] - state[j], axis=-1)
    if np.std(d) < 1e-12 or np.std(s) < 1e-12:
        return float("nan")
    return float(spearmanr(d, s).statistic)


@torch.no_grad()
def moment_diagnostics(z, horizons=(1, 2, 4, 8)):
    output = {}
    for h in horizons:
        s, n = second_moments(z, h)
        values, vectors = torch.linalg.eigh(s.double())
        ne = n.double() @ vectors
        alpha = (vectors * ne).sum(-2) / ne.norm(dim=-2).clamp_min(1e-12)
        commutator = n.double() @ s.double() - s.double() @ n.double()
        output[f"align_h{h}"] = alpha.mean(-1).cpu().tolist()
        output[f"commutator_h{h}"] = (commutator.norm(dim=(-2, -1)) / (s.norm(dim=(-2, -1)) * n.norm(dim=(-2, -1))).clamp_min(1e-12)).cpu().tolist()
        output[f"spectrum_h{h}"] = values.cpu().tolist()
    return output
