"""Observable response moments, pre-command features and profiled risk."""

import numpy as np
import torch


def flatten(d):
    x = d["observations"].astype(float)
    return (
        x[:, :-1].reshape(-1, 32),
        d["actions"].reshape(-1, 2).astype(float),
        np.diff(x, axis=1).reshape(-1, 32),
    )


class Teacher:
    def __init__(self, d, U):
        x, a, dx = flatten(d)
        self.U = U
        self.P = np.linalg.eigh(np.cov(x.T))[1][:, -8:]
        self.D = np.linalg.lstsq(a, dx @ U, rcond=None)[0]
        self.b = np.linalg.lstsq(x, dx @ U - a @ self.D, rcond=None)[0]

    def data(self, d):
        x, a, dx = flatten(d)
        residual = dx @ self.U - x @ self.b - a @ self.D
        return x, a, residual, product(residual, a)


def product(residual, a):
    return (residual[:, :, None] * a[:, None, :]).reshape(-1, 4)


def quad(z):
    i, j = np.triu_indices(z.shape[1])
    if torch.is_tensor(z):
        return torch.cat((torch.ones_like(z[:, :1]), z, z[:, i] * z[:, j]), 1)
    return np.column_stack((np.ones(len(z)), z, z[:, i] * z[:, j]))


def ridge(f, y):
    return np.linalg.solve(f.T @ f + 0.001 * len(f) * np.eye(f.shape[1]), f.T @ y)


def predict(z, y, v):
    m, s = z.mean(0), z.std(0).clip(0.0001)
    return quad((v - m) / s) @ ridge(quad((z - m) / s), y)


def profiled(w, fit, test):
    x, y = fit
    z = x @ w.T
    m, s = z.mean(0), z.std(0, unbiased=False).clamp_min(0.0001)
    f = quad((z - m) / s)
    d = torch.linalg.solve(
        f.T @ f
        + 0.001 * len(f) * torch.eye(f.shape[1], dtype=f.dtype, device=f.device),
        f.T @ y,
    )
    e = quad((test[0] @ w.T - m) / s) @ d - test[1]
    return e.square().sum(1).mean()


def prefix(z, a):
    # Strict lower triangular mask. Each row predicts the coefficient of a_j.
    n, t, k = a.shape
    mask = torch.ones(t, t, device=a.device, dtype=a.dtype).tril(-1)
    return torch.cat(
        [
            z[:, None].expand(-1, t, -1),
            (mask[None, :, :, None] * a[:, None]).flatten(2),
            torch.eye(t, device=a.device, dtype=a.dtype)[None].expand(n, -1, -1),
        ],
        -1,
    )
