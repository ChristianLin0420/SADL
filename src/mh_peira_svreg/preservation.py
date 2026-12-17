"""Training-only action-selected teacher scores and a cross-fitted spectral constraint."""

from dataclasses import dataclass

import torch
from torch import nn


def center(x):
    return x - x.mean(-2, keepdim=True)


def whiten(x, ridge=1e-7):
    """Right transform for centered columns, with a relative numerical floor."""
    v, q = torch.linalg.eigh(x.mT @ x / x.shape[-2])
    scale = v.clamp_min(ridge * v[..., -1:].clamp_min(1e-10)).rsqrt()
    return (q * scale.unsqueeze(-2)) @ q.mT


def corr(x, y):
    return (x * y).sum(-2) / (x.norm(dim=-2) * y.norm(dim=-2)).clamp_min(1e-12)


@dataclass
class Anchor:
    selected: torch.Tensor
    random: torch.Tensor
    all_scores: torch.Tensor
    mask: torch.Tensor
    correlation: torch.Tensor
    cutoff: torch.Tensor


@torch.no_grad()
def select_anchor(teacher, history, seeds):
    """Canonical axes from the first half, replicated against an episode-shift null.

    Inputs have shape (replicas, episodes, time, channels). Return frozen maps
    from raw teacher features to score vectors. Intercepts are fitted separately.
    """
    if (
        teacher.shape[:3] != history.shape[:3]
        or teacher.ndim != 4
        or len(seeds) != len(teacher)
    ):
        raise ValueError("aligned teacher and pre-source histories required")
    if (
        teacher.size(1) < 8
        or teacher.size(1) % 2
        or teacher.size(-1) > history.size(-1)
    ):
        raise ValueError("need even episode count >=8 and sufficient history columns")
    if not torch.isfinite(teacher).all() or not torch.isfinite(history).all():
        raise ValueError("nonfinite anchor inputs")
    z, zv = [center(a.flatten(1, 2).double()) for a in teacher.chunk(2, 1)]
    h, hv = [center(a.flatten(1, 2).double()) for a in history.chunk(2, 1)]
    s, w = whiten(z), whiten(h)
    u, _, vt = torch.linalg.svd((z @ s).mT @ (h @ w) / z.shape[1], full_matrices=False)
    axes = s @ u
    x, y = zv @ axes, hv @ (w @ vt.mT)
    actual = corr(x, y)
    null = torch.stack(
        [
            corr(x, y.roll(i * teacher.size(2), 1))
            for i in range(1, teacher.size(1) // 2)
        ]
    )
    threshold = null.amax(0).clamp_min(0.10)
    mask = actual > threshold
    k = axes.size(-1)
    random = torch.stack(
        [
            torch.randn(
                k,
                k,
                dtype=torch.float64,
                generator=torch.Generator().manual_seed(870000 + i),
            )
            for i in seeds
        ]
    ).to(x.device)
    random = s @ torch.linalg.qr(random).Q
    return Anchor(
        axes * mask[:, None], random * mask[:, None], axes, mask, actual, threshold
    )


def spectral_error(residual_cov):
    # Envelope derivative of lambda_max. At a tie select a valid subgradient.
    mat = (residual_cov + residual_cov.mT) * 0.5
    with torch.no_grad():
        v = torch.linalg.eigh(mat).eigenvectors[..., -1:]
    return (v.mT @ mat @ v).squeeze(-1).squeeze(-1).clamp_min(0)


def covariance(x):
    return x.mT @ x / x.size(-2)


class Preservation(nn.Module):
    """Exact sufficient statistics for linear encoders of the form X @ W.

    CCA and all statistics are frozen. The student and its ridge decoder remain
    differentiable. Episode folds are disjoint, with a fit-fold intercept.
    """

    def __init__(self, features, teacher_map, epsilon, rate=0.02, cap=0.5, ridge=1e-5):
        super().__init__()
        if not 0 <= epsilon <= 1 or not rate > 0 or not cap > 0 or not ridge > 0:
            raise ValueError("invalid constraint")
        if (
            features.ndim != 4
            or features.size(1) % 2
            or features.size(1) < 2
            or features.size(-1) != teacher_map.size(-2)
        ):
            raise ValueError("expected even disjoint folds and compatible map")
        x, v = [a.flatten(1, 2).detach().double() for a in features.chunk(2, 1)]
        mu = x.mean(1, keepdim=True)
        self.register_buffer("mean", mu)
        self.register_buffer("fit", covariance(x - mu))
        self.register_buffer("score", covariance(v - mu))
        self.register_buffer("target", teacher_map.detach().double().clone())
        self.register_buffer("dual", x.new_zeros(len(x)))
        self.register_buffer("settings", x.new_tensor([epsilon, rate, cap, ridge]))

    def residual_map(self, w):
        # w has shape (replicas,input,latent)
        gram = w.mT @ self.fit @ w
        eye = torch.eye(w.shape[-1], device=w.device, dtype=w.dtype)
        return self.target - w @ torch.linalg.solve(
            gram + self.settings[3] * eye, w.mT @ self.fit @ self.target
        )

    def forward(self, w, heldout=None):
        with torch.autocast(device_type=w.device.type, enabled=False):
            r = self.residual_map(w.double())
            c = (
                self.score
                if heldout is None
                else covariance(heldout.double().flatten(1, -2) - self.mean)
            )
            error = spectral_error(r.mT @ c @ r)
            violation = error - self.settings[0]
            penalty = self.dual.clone() * violation + 0.5 * violation.relu().square()
            if not torch.isfinite(penalty).all():
                raise FloatingPointError("nonfinite preservation penalty")
            return penalty, error.detach()

    @torch.no_grad()
    def update(self, error):
        if self.training:
            eps, rate, cap, _ = self.settings
            self.dual.copy_(
                (self.dual + rate * (error.detach() - eps)).clamp_min(0).minimum(cap)
            )
