"""Multi-horizon PEIRA, with a separate exact energy for derivative checks."""
from __future__ import annotations

import logging
import math

import torch
from torch import nn

LOG = logging.getLogger(__name__)


def _configuration(horizons, weights, reg):
    horizons = tuple(horizons)
    if not horizons or any(not isinstance(h, int) or h <= 0 for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be distinct positive integers")
    weights = tuple(weights) if weights is not None else (1.,) * len(horizons)
    regs = (float(reg),) * len(horizons) if isinstance(reg, (float, int)) else tuple(reg)
    if len(weights) != len(horizons) or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("one finite positive weight is required per horizon")
    if len(regs) != len(horizons) or any(not math.isfinite(r) or r <= 0 for r in regs):
        raise ValueError("one finite positive ridge is required per horizon")
    return horizons, tuple(w / sum(weights) for w in weights), regs


def _validate(z, horizons):
    if z.ndim not in (3, 4) or min(z.shape) < 1 or not z.is_floating_point():
        raise ValueError("expected nonempty floating [B,T,D] or independent [R,B,T,D]")
    if z.shape[-2] <= max(horizons):
        raise ValueError("sequence length must exceed every configured horizon")
    if not torch.isfinite(z).all():
        raise ValueError("latents must be finite")


def second_moments(z, horizon):
    """Uncentered symmetrized moments; leading replica axes remain independent."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        z = z if z.dtype == torch.float64 else z.float()
        d = z.shape[-1]
        x = z[..., :-horizon, :].reshape(*z.shape[:-3], -1, d)
        y = z[..., horizon:, :].reshape(*z.shape[:-3], -1, d)
        xy = y.transpose(-1, -2) @ x
        s = (xy + xy.transpose(-1, -2)) / x.shape[-2]
        n = (x.transpose(-1, -2) @ x + y.transpose(-1, -2) @ y) / x.shape[-2]
    return s, n


def _inverse(n, reg):
    """SPD solve in float64. Any stabilization is explicit and logged."""
    a = (n + n.transpose(-1, -2)).double() * .5
    eye = torch.eye(n.shape[-1], dtype=torch.float64, device=n.device).expand_as(a)
    a = a + reg * eye
    for jitter in (0., 1e-4, 1e-3):
        q, info = torch.linalg.solve_ex(a + jitter * eye, eye, check_errors=False)
        if not info.any() and torch.isfinite(q).all():
            if jitter:
                LOG.warning("PEIRA solve stabilized: jitter=%g condition=%s", jitter, torch.linalg.cond(a).detach().cpu().tolist())
            return ((q + q.transpose(-1, -2)) * .5).to(n.dtype), jitter
    raise RuntimeError("PEIRA solve failed after logged jitter retries")


def energy_from_moments(sigma, noise, reg):
    with torch.autocast(device_type=sigma.device.type, enabled=False):
        q, jitter = _inverse(noise, reg)
        p = sigma @ q
        trace_p = p.diagonal(dim1=-2, dim2=-1).sum(-1)
        energy = -.5 * trace_p + .5 * reg * noise.diagonal(dim1=-2, dim2=-1).sum(-1)
    return {"energy": energy, "trace_P": trace_p, "mode_scores": p.diagonal(dim1=-2, dim2=-1), "jitter": energy.new_tensor(jitter)}


def direct_mh_peira_energy(z, horizons=(1, 2, 4, 8), weights=None, reg=.1):
    """Differentiable exact energy, including solve derivatives and Hessians."""
    horizons, weights, regs = _configuration(horizons, weights, reg)
    _validate(z, horizons)
    total = z.new_zeros(z.shape[:-3])
    for h, weight, ridge in zip(horizons, weights, regs):
        s, n = second_moments(z, h)
        total = total + weight * energy_from_moments(s, n, ridge)["energy"]
    return total


class MHPEIRALoss(nn.Module):
    """Exact current-moment first derivative at step zero, EMA approximation later.

    With replicas=None input is [B,T,D] and loss is scalar. replicas=R accepts
    [R,B,T,D] and returns R independent losses, for batched seed experiments.
    Reconstruct with the saved run configuration when loading state_dict.
    """
    def __init__(self, latent_dim, horizons=(1, 2, 4, 8), weights=None, reg=.1,
                 ema_lr=.5, ema_lr_min=.05, total_steps=50000, replicas=None):
        super().__init__()
        self.horizons, weights, regs = _configuration(horizons, weights, reg)
        if latent_dim <= 0 or (replicas is not None and replicas <= 0):
            raise ValueError("latent dimension and replica count must be positive")
        if not 0 < ema_lr_min <= ema_lr <= 1 or total_steps <= 0:
            raise ValueError("require 0<ema_lr_min<=ema_lr<=1 and positive total_steps")
        self.latent_dim, self.replicas = latent_dim, replicas
        shape = (len(self.horizons),) + (() if replicas is None else (replicas,)) + (latent_dim, latent_dim)
        self.register_buffer("sigma", torch.zeros(shape))
        self.register_buffer("noise", torch.zeros(shape))
        self.register_buffer("step", torch.zeros((), dtype=torch.long))
        self.register_buffer("schedule", torch.tensor([ema_lr, ema_lr_min, total_steps], dtype=torch.float64))
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float64))
        self.register_buffer("regs", torch.tensor(regs, dtype=torch.float64))

    def forward(self, z, *, update_ema=None):
        with torch.autocast(device_type=z.device.type, enabled=False):
            return self._forward_full_precision(z, update_ema=update_ema)

    def _forward_full_precision(self, z, *, update_ema=None, moments_fn=second_moments):
        _validate(z, self.horizons)
        ndim = 3 if self.replicas is None else 4
        if z.ndim != ndim or z.shape[-1] != self.latent_dim or (ndim == 4 and len(z) != self.replicas):
            raise ValueError("latent shape does not match configured dimension/replicas")
        update = self.training if update_ema is None else update_ema
        step = int(self.step.item())
        if not update and not step:
            raise RuntimeError("initialize EMA with a training batch before evaluation")
        hi, low, total_steps = self.schedule.tolist()
        eta = 1. if step == 0 else low + (hi - low) * .5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))
        output = {"mh_peira_eta": z.new_tensor(eta)}
        aux, energy = z.new_zeros(z.shape[:-3]), z.new_zeros(z.shape[:-3])
        moments = []
        for i, (h, weight, ridge) in enumerate(zip(self.horizons, self.weights.tolist(), self.regs.tolist())):
            s, n = moments_fn(z, h)
            with torch.no_grad():
                if update:
                    es = s.detach().to(self.sigma.dtype) if step == 0 else self.sigma[i].lerp(s.detach().to(self.sigma.dtype), eta)
                    en = n.detach().to(self.noise.dtype) if step == 0 else self.noise[i].lerp(n.detach().to(self.noise.dtype), eta)
                else:
                    es, en = self.sigma[i], self.noise[i]
                q, jitter = _inverse(en, ridge)
                qs = q @ es @ q
                trace = (es @ q).diagonal(dim1=-2, dim2=-1).sum(-1)
                e = -.5 * trace + .5 * ridge * en.diagonal(dim1=-2, dim2=-1).sum(-1)
                moments.append((es, en))
            with torch.autocast(device_type=z.device.type, enabled=False):
                q, qs = q.to(s.dtype), qs.to(s.dtype)
                a = -.5 * (q * s).sum((-2, -1)) + .5 * (qs * n).sum((-2, -1)) + .5 * ridge * n.diagonal(dim1=-2, dim2=-1).sum(-1)
            aux, energy = aux + weight * a, energy + weight * e
            output.update({f"energy_h{h}": e.detach(), f"trace_P_h{h}": trace.detach(), f"jitter_h{h}": z.new_tensor(jitter), f"pairs_h{h}": z.new_tensor(z.shape[-3] * (z.shape[-2] - h))})
        if update:
            with torch.no_grad():
                for i, (s, n) in enumerate(moments):
                    self.sigma[i].copy_(s)
                    self.noise[i].copy_(n)
                self.step.add_(1)
        return {"loss": aux, "energy": energy.detach(), "neg_energy": -energy.detach(), **output}
