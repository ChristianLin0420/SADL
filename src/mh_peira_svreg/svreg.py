"""Sliced variance floor, including independent-replica experiment support."""
import torch
from torch import nn


class SVRegLoss(nn.Module):
    def __init__(self, num_projections=128, floor=1., eps=1e-8):
        super().__init__()
        if num_projections <= 0 or floor <= 0 or eps <= 0:
            raise ValueError("positive projection count, floor, and epsilon required")
        self.num_projections, self.floor, self.eps = num_projections, floor, eps

    def forward(self, z, *, directions=None, generator=None):
        if z.ndim not in (3, 4) or z.shape[-3] * z.shape[-2] < 2:
            raise ValueError("need at least two observations in [B,T,D] or [R,B,T,D]")
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = z if z.dtype == torch.float64 else z.float()
            if directions is None:
                directions = torch.randn(*z.shape[:-3], z.shape[-1], self.num_projections, dtype=z.dtype, device=z.device, generator=generator)
                directions = directions / directions.norm(dim=-2, keepdim=True).clamp_min(self.eps)
            else:
                directions = directions.to(z)
            flat = z.reshape(*z.shape[:-3], -1, z.shape[-1])
            projected = flat @ directions
            std = (projected.var(dim=-2, correction=0) + self.eps).sqrt()
            return (self.floor - std).clamp_min(0).square().mean(-1)
