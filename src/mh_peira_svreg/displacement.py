"""Matched point and probabilistic displacement models with independent batched weights."""

import math
import torch
from torch import nn


class Heads(nn.Module):
    def __init__(self, k, count, seed, device="cpu"):
        super().__init__()
        self.n = count
        self.net = nn.ParameterList()
        g = torch.Generator(device=device).manual_seed(seed)
        for i, o in [(k + 10, 64), (64, 64), (64, 7)]:
            w = torch.empty(1, i, o, device=device).uniform_(
                -1 / i**0.5, 1 / i**0.5, generator=g
            )
            self.net.append(nn.Parameter(w.repeat(count * 3, 1, 1)))
            self.net.append(nn.Parameter(torch.zeros(count * 3, 1, o, device=device)))

    def forward(self, x):
        x = x.repeat(3, 1, 1)
        for j in range(0, 6, 2):
            x = x @ self.net[j] + self.net[j + 1]
            if j < 4:
                x = x.tanh()
        return x


def components(out):
    # Match initial point, single component and mixture means up to the second free center.
    m = out[..., :4].unflatten(-1, (2, 2))
    sd = 0.04 + torch.nn.functional.softplus(out[..., 4:6] - 2)
    logp = torch.stack([out[..., 6], torch.zeros_like(out[..., 6])], -1).log_softmax(-1)
    return m, sd, logp


def losses(out, y):
    m, sd, logp = components(out)
    err = (m - y.repeat(3, 1, 1).unsqueeze(-2)).square().sum(-1)
    log = -0.5 * err / sd.square() - 2 * sd.log() - math.log(2 * math.pi)
    n = len(y)
    return torch.cat(
        [
            err[:n, :, 0],
            -log[n : 2 * n, :, 0],
            -torch.logsumexp((logp + log)[2 * n :], -1),
        ]
    )


def expected(out, goal, eps):
    m, sd, logp = components(out)
    n = len(goal)
    d = m - goal.repeat(3, 1, 1).unsqueeze(-2)
    point = d[:n, :, 0].norm(dim=-1)
    v = (d[n:].unsqueeze(-2) + sd[n:, ..., None, None] * eps).norm(dim=-1).mean(-1)
    return torch.stack([point, v[:n, :, 0], (v[n:] * logp[2 * n :].exp()).sum(-1)])
