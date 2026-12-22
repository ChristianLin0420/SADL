"""Binary event decisions with two equally weighted rows and a common command bank."""

import math
import torch
import torch.nn.functional as F


def costs(y):
    """Return twice the selection and assignment regret, each in {0,1,2}."""
    if (
        y.ndim != 3
        or y.size(1) != 2
        or y.size(2) < 2
        or not ((y == 0) | (y == 1)).all()
    ):
        raise ValueError("expected binary [block,2,actions]")
    a, b = y.float().unbind(1)
    own = a[:, :, None] + b[:, None, :]
    best = torch.maximum(own, own.transpose(1, 2))
    return torch.stack([best.amax((1, 2), keepdim=True) - best, best - own], 1).flatten(
        2
    )


def margins(s, c):
    """Maximum bad pair score minus maximum good pair score for each component/level."""
    a, b = s.unbind(1)
    q = (a[:, :, None] + b[:, None, :]).flatten(1)[:, None, None, :] / 2
    bad = c[:, :, None, :] >= s.new_tensor([1, 2])[None, None, :, None]
    return q.masked_fill(~bad, -torch.inf).amax(-1) - q.masked_fill(
        bad, -torch.inf
    ).amax(-1)


def risks(s, c, tau):
    if tau <= 0:
        raise ValueError("positive temperature required")
    return F.softplus(margins(s, c) / tau).sum(2) / (2 * math.log(2))


def robust(s, c, radius):
    """Valid simultaneously for every score perturbation of infinity norm <= radius."""
    if radius < 0:
        raise ValueError("negative radius")
    return (margins(s, c) >= -2 * radius).float().sum(2) / 2


def project(w, protect=16):
    if not 0 <= protect < w.shape[-1]:
        raise ValueError("invalid protection dimension")
    return torch.cat([torch.zeros_like(w[..., :protect]), w[..., protect:]], -1)


def common(g, h):
    """Nearest point to zero on a segment. Inputs are already projected."""
    d = g - h
    t = (-(h * d).sum() / d.square().sum().clamp_min(1e-30)).clamp(0, 1)
    return h + t * d, t


def worst_regret(scores, y, radius):
    """Exact box adversary with adverse ties, independent perturbations for each row."""
    if radius < 0 or scores.shape != y.shape:
        raise ValueError("nonnegative radius and matching utilities required")
    possible = scores >= scores.amax(-1, keepdim=True) - 2 * radius
    worst = y.to(scores.dtype).masked_fill(~possible, torch.inf).amin(-1)
    return (y.amax(-1) - worst).mean(-1)
