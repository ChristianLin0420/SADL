"""Observation filters for retention and centered action forecasts."""

import numpy as np
import torch
from .response import Response, overlap


def sym(a, b):
    p = a @ b.T
    return (p + p.T) / 2


class Targets(Response):
    def __init__(self, d, seed):
        super().__init__(d, seed)
        x = d["observations"].astype(float) @ self.U
        self.coefs = {}
        for h in (1, 5):
            xx = x[:, 1:-h].reshape(-1, 8)
            a = d["actions"][:, 1 : x.shape[1] - h].reshape(-1, 2)
            self.coefs[h] = np.linalg.lstsq(
                np.c_[xx, a], x[:, h + 1 :].reshape(-1, 8) - xx, rcond=None
            )[0]

    def moments(self, d, shifts):
        x = d["observations"].astype(float) @ self.U
        a = d["actions"][:, 1:-4].astype(float)
        xx = x[:, 1:-5].reshape(-1, 8)
        f = np.c_[xx @ self.whiten, d["actions"][:, :-5].reshape(-1, 2)] @ self.rotate
        i, j = np.triu_indices(10)
        phi = f[:, i] * f[:, j] * np.where(i == j, 1 / np.sqrt(2.0), 1) - self.center
        B = np.c_[xx, a.reshape(-1, 2)]
        v = np.column_stack(
            [
                (x[:, 1 + h : 124 + h].reshape(-1, 8) - xx - B @ self.coefs[h])
                @ self.std
                for h in (1, 5)
            ]
        )
        for shift in shifts:
            action = np.roll(a, shift, 0).reshape(-1, 2)
            K = np.concatenate(
                [v.T @ (phi * u[:, None]) for u in action.T], axis=1
            ) / len(v)
            yield K[:8], K[8:]

    def filters(self, M):
        eigenvalues, V = np.linalg.eigh(M)
        return np.linalg.qr(self.U @ self.std @ V[:, -2:])[0], float(eigenvalues[-2])

    def estimate(self, fold):
        parts = [
            {k: fold[k][sl] for k in ("observations", "actions")}
            for sl in [
                slice(len(fold["actions"]) // 2),
                slice(len(fold["actions"]) // 2, None),
            ]
        ]
        a, b = [list(self.moments(p, range(21))) for p in parts]
        spectra = []
        for (A, H), (B, J) in zip(a, b):
            S = (sym(A, J) + sym(B, H)) / 2
            spectra.append(self.filters(S))
        A, H = a[0]
        B, J = b[0]
        full, lam = spectra[0]
        single = self.filters(sym(A, B))[0]
        shifted = spectra[1][0]
        score = overlap(self.filters(sym(A, H))[0], self.filters(sym(B, J))[0])
        cutoff = float(np.quantile([v for _, v in spectra[1:]], 0.95))
        return dict(
            full=full,
            single=single,
            shifted=shifted,
            overlap=score,
            lam=lam,
            cutoff=cutoff,
            ok=bool(score > 0.5 and lam > max(0, cutoff)),
        )


def decoder(w, fit, target, ridge=0.001):
    if ridge <= 0:
        raise ValueError("ridge")
    c = w.mT @ fit
    return torch.linalg.solve(
        c @ w + ridge * torch.eye(w.shape[-1], device=w.device, dtype=w.dtype),
        c @ target,
    )


def level(w, D, U, C):
    r = w @ D - U
    return (r * (C @ r)).sum((-1, -2)) / U.shape[-1]


def use_loss(actual, twin_a, twin_b, label):
    return ((actual - twin_a - label) * (actual - twin_b - label)).flatten(1).mean(1)
