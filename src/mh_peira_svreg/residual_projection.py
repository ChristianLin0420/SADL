"""Condition both views on identical pre-source information, within replica."""

import torch


def action_history(actions, length):
    """[... B, T-1, A] -> [... B, T-1-L, L*A], oldest first.

    Pair i has source frame i+L and target frame i+L+1. Action j drives
    frame j to j+1. No padding or crossing episode boundaries.
    """
    if actions.ndim not in (3, 4) or not 0 < length < actions.shape[-2]:
        raise ValueError("need 0 < history length < number of transitions")
    windows = actions[..., :-1, :].unfold(-2, length, 1)
    return windows.transpose(-1, -2).flatten(-2)


@torch.no_grad()
def basis(features):
    """Thin SVD with a per-replica numerical rank. Never construct an n*n matrix."""
    if features.requires_grad or not features.is_floating_point():
        raise ValueError("conditioning must be fixed floating data")
    if features.ndim not in (3, 4) or not torch.isfinite(features).all():
        raise ValueError("expected finite [..., B, pairs, columns]")
    w = features.flatten(-3, -2)
    n, d = w.shape[-2:]
    if not 0 < d < n:
        raise ValueError("need fewer conditioning columns than pairs")
    # Input float32 features can include repeated or exactly null columns.
    u, s, _ = torch.linalg.svd(w.double(), full_matrices=False)
    tol = torch.finfo(torch.float64).eps * max(n, d) * s[..., :1]
    keep = s > tol
    return (u * keep.unsqueeze(-2)).to(
        torch.float64 if w.dtype == torch.float64 else torch.float32
    ), keep.sum(-1)


@torch.no_grad()
def full_rank_basis(features):
    """Cholesky QR for large batches of tall, full-rank random designs only."""
    if features.requires_grad or not features.is_floating_point():
        raise ValueError("conditioning must be fixed floating data")
    w = features.flatten(-3, -2).double()
    if w.shape[-2] <= w.shape[-1] or not torch.isfinite(w).all():
        raise ValueError("expected finite tall conditioning matrix")
    lower = torch.linalg.cholesky(w.mT @ w)
    q = torch.linalg.solve_triangular(lower, w.mT, upper=False).mT
    error = (q.mT @ q - torch.eye(q.shape[-1], device=q.device)).abs().amax()
    if not error < 1.0e-8:
        raise ValueError("ill-conditioned history, use SVD")
    rank = torch.full(q.shape[:-2], q.shape[-1], dtype=torch.long, device=q.device)
    return (
        q.to(torch.float64 if features.dtype == torch.float64 else torch.float32),
        rank,
    )
