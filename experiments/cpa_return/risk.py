"""S is [root,context,action]. Float targets, in comparable return units."""

import torch
import torch.nn.functional as F


def span(v):
    return v.amax(-1) - v.amin(-1)


def terms(s, q):
    e = s - q
    c = e.mean(1, keepdim=True)
    return span(c[:, 0]), span(e - c).amax(1)


def losses(s, q):
    a, b = terms(s, q)
    e = s - q
    d = s.unsqueeze(-1) - s.unsqueeze(-2)
    diff = q.unsqueeze(-1) - q.unsqueeze(-2)
    good = diff > 0
    rank = (F.softplus(-d * 4) * diff.relu()).sum((-1, -2)) / good.sum(
        (-1, -2)
    ).clamp_min(1)
    opt = q.amax(2, keepdim=True)
    structured = (s + opt - q).amax(-1) - s.masked_fill(q < opt, -torch.inf).amax(-1)
    return dict(
        mse=e.square().mean((1, 2)),
        rank=rank.mean(1),
        setloss=structured.mean(1),
        worst=span(e).amax(1),
        common=a,
        interaction=b,
    )


def metrics(s, q):
    a, b = terms(s, q)
    best = q.amax(2)
    chosen = q.gather(2, s.argmax(2, keepdim=True)).squeeze(2)
    assert ((best - chosen).amax(1) <= a + b + 2e-5).all()
    c = q[:, 0] - q[:, 1]
    d = s[:, 0] - s[:, 1]
    gap = c[:, :, None] - c[:, None, :]
    est = d[:, :, None] - d[:, None, :]
    mask = gap > 0
    rev = (q[:, 0, :, None] > q[:, 0, None, :]) & (q[:, 1, :, None] < q[:, 1, None, :])

    def acc(v):
        return (((est > 0).float() + 0.5 * (est == 0)) * v).sum() / v.sum().clamp_min(1)

    assign = ((gap.relu() - (est >= 0) * gap) * 0.5).amax((1, 2))
    assert (assign <= b + 1e-5).all()
    return dict(
        A=a.mean(),
        B=b.mean(),
        regret=(best - chosen).mean(),
        value=chosen.mean(),
        assign=acc(mask),
        rev=acc(rev),
        assign_loss=assign.mean(),
    )
