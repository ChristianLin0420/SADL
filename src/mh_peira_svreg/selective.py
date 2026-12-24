"""Observation-space history regression, independent of trainable encoder."""

import torch
from .mh_peira import energy_from_moments


def legs(x, a, h=10, shift=False):
    if x.shape[-2] != a.shape[-2] + 1 or h < 1 or h >= a.shape[-2]:
        raise ValueError("history/window")
    H = a[:, :-1].unfold(1, h, 1).transpose(-1, -2).flatten(-2)
    if shift:
        H = H.roll(1, 0)
    return H.flatten(0, 1), x[:, h:-1].flatten(0, 1), x[:, h + 1 :].flatten(0, 1)


def fit(x, a, h=10, shift=False):
    H, X, Y = legs(x, a, h, shift)
    return torch.linalg.solve(
        H.T @ H + 1e-6 * torch.eye(H.size(1), device=x.device, dtype=x.dtype),
        H.T @ torch.cat([X, Y], -1),
    ).chunk(2, -1)


def sym(a):
    return a + a.mT


def history_product(G, left, right):
    A, B = left
    C, D = right
    return 0.5 * sym(A.mT @ G @ D + C.mT @ G @ B)


def moment(S, M, U=None):
    if U is None:
        return S - M
    P = U @ U.mT
    Q = torch.eye(S.size(-1), device=S.device, dtype=S.dtype) - P
    return S - Q @ M @ Q


def direct(W, S, N, ridge=0.1):
    return energy_from_moments(W @ S @ W.mT, W @ N @ W.mT, ridge)["energy"]


def auxiliary(W, S, N, emaS, emaN, ridge=0.1):
    with torch.no_grad():
        A = W @ emaS @ W.mT
        B = W @ emaN @ W.mT
        D = torch.linalg.inv(
            B + ridge * torch.eye(B.size(-1), dtype=B.dtype, device=B.device)
        )
    V = W @ N @ W.mT
    return 0.5 * ((D @ A @ D) * V - D * (W @ S @ W.mT)).sum() + 0.5 * ridge * V.trace()
