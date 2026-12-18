"""Action-response estimation with disjoint preconditioning and cross-product folds."""

import numpy as np
import torch


def root(x, exponent):
    vals, v = np.linalg.eigh((x + x.T) / 2)
    return (v * vals.clip(1e-7) ** exponent) @ v.T


class Response:
    """Uses only noisy observations and commands. Columns 0..7 are PCA axes."""

    def __init__(self, d, seed):
        x = d["observations"].reshape(-1, 32).astype(float)
        self.C = np.cov(x.T, bias=True)
        self.U = np.linalg.eigh(self.C)[1][:, -8:]
        self.whiten = root(self.U.T @ self.C @ self.U, -0.5)
        self.rotate = np.linalg.qr(
            np.random.default_rng(seed + 830000).normal(size=(10, 10))
        )[0]
        state, action, target, phi = self.features(d)
        self.center = phi.mean(0)
        design = np.c_[state, action]
        self.coef = np.linalg.lstsq(design, target, rcond=None)[0]
        resid = target - design @ self.coef
        self.V = resid.T @ resid / len(resid)
        self.std = root(self.V, -0.5)

    def features(self, d):
        x = d["observations"].astype(float) @ self.U
        s = x[:, 1:-1].reshape(-1, 8)
        a = d["actions"][:, 1:].reshape(-1, 2).astype(float)
        f = np.c_[s @ self.whiten, d["actions"][:, :-1].reshape(-1, 2)] @ self.rotate
        i, j = np.triu_indices(10)
        phi = f[:, i] * f[:, j] * np.where(i == j, 1 / np.sqrt(2.0), 1.0)
        return s, a, x[:, 2:].reshape(-1, 8) - s, phi

    def block(self, d, shifts):
        s, a, y, phi = self.features(d)
        phi -= self.center
        resid = (y - np.c_[s, a] @ self.coef) @ self.std
        n = len(s)

        def moment(shift):
            aa = np.roll(a, 127 * shift, axis=0)
            return np.concatenate(
                [resid.T @ (phi * b[:, None]) / n for b in aa.T], axis=1
            )

        return [moment(shift) for shift in shifts], resid.T @ a / n

    def matrix(self, A, B):
        # Signed, variance-normalized cross-moment in observation coordinates.
        G = (A @ B.T + B @ A.T) / 2
        T = self.whiten @ root(self.V, 0.5)
        R = T @ G @ T.T
        scale = np.linalg.norm(R, ord=2)
        L = self.C @ self.U @ self.whiten
        return L @ R @ L.T / max(scale, 1e-12)


def overlap(a, b):
    def basis(x):
        return np.linalg.svd(x, full_matrices=False)[0][:, :2]

    return np.linalg.norm(basis(a).T @ basis(b)) ** 2 / 2


def reward(w, C, G, ridge=0.001):
    """Trace reward per replica. C and G are frozen training statistics."""
    if ridge <= 0:
        raise ValueError("positive ridge required")
    x = w.double()
    A = x.mT @ C @ x + ridge * torch.eye(w.size(2), device=w.device, dtype=x.dtype)
    z = torch.linalg.solve(A, x.mT @ G @ x)
    return z.diagonal(dim1=1, dim2=2).sum(1)
