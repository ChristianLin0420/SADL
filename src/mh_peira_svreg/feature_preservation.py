"""Batch implementation for feature-level experiments."""
import torch
from .preservation import center, covariance, spectral_error


def feature_error(z, teacher_scores, fit_ids, score_ids, ridge=1e-5):
    """Nonlinear encoder interface, with episode IDs guarding cross-fit leakage.

    Both tensors are [replica,episode,time,feature]. Concatenate fit and
    scoring folds in that order. Only the current features carry gradients.
    """
    if (
        z.ndim != 4
        or z.shape[:3] != teacher_scores.shape[:3]
        or not len(fit_ids)
        or not len(score_ids)
        or set(fit_ids) & set(score_ids)
        or len(fit_ids) + len(score_ids) != z.shape[1]
        or ridge <= 0
    ):
        raise ValueError("need aligned features and disjoint episode folds")
    with torch.autocast(device_type=z.device.type, enabled=False):

        def fold(x):
            a, b = x[:, : len(fit_ids)].flatten(1, 2), x[:, len(fit_ids) :].flatten(
                1, 2
            )
            return center(a), b - a.mean(1, keepdim=True)

        x, v = fold(z.double())
        u, t = fold(teacher_scores.detach().double())
        eye = torch.eye(x.size(-1), device=x.device, dtype=x.dtype)
        coef = torch.linalg.solve(covariance(x) + ridge * eye, x.mT @ u / x.size(1))
        return spectral_error(covariance(t - v @ coef))
