"""Shared-action supervision for matched object interventions."""

import torch
from torch import nn


def center(x, dim):
    return x - x.mean(dim, keepdim=True)


def alignment(pred, target, weight=7.0, shuffle=False, absolute=False):
    """Predictions and independently observed responses [context, pose, action, output]."""
    if (
        pred.shape != target.shape
        or pred.ndim != 4
        or min(pred.shape[1:3]) < 2
        or weight < 0
    ):
        raise ValueError("require matched pose and action axes, nonnegative weight")
    e = pred - target.detach()
    a = center(e, 2)
    if shuffle:
        if a.shape[1] != 2:
            raise ValueError("shuffle requires pairs")
        a = torch.stack([a[:, 0], a[:, 1].roll(1, 0)], 1)
    interaction = center(a, 1)
    mse = a.square().mean()
    mixed = interaction.square().mean()
    loss = (
        e.square().mean() if absolute else (mse + weight * mixed) / (1 + weight * 0.5)
    )
    return loss, {"ordinary": mse.detach(), "mixed": mixed.detach()}


def preserve(reference, current, rank=16):
    if reference.shape != current.shape or not 0 < rank < current.size(-1):
        raise ValueError("incompatible projector")
    return torch.cat([reference.detach()[..., :rank], current[..., rank:]], dim=-1)


class Response(nn.Module):
    def __init__(self, outputs, rank=8):
        super().__init__()
        self.outputs = outputs
        self.state = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 64),
            nn.SiLU(),
            nn.Linear(64, rank * outputs),
        )
        self.commands = nn.Sequential(nn.Linear(60, 64), nn.SiLU(), nn.Linear(64, rank))
        self.offset = nn.Linear(384, outputs)

    def forward(self, features, action):
        z = torch.cat([features[:, :2], features[:, 2:].expand(-1, 2, -1)], -1)
        w = self.state(z).reshape(*z.shape[:2], self.outputs, -1)
        return self.offset(z)[:, :, None, :] + torch.einsum(
            "bpdr,bkr->bpkd", w, self.commands(action)
        )
