"""Frozen, label-free-at-deployment calibration on projected costs."""

import torch


def features(w, x, g, u):
    # All candidates in a bank must enter the same symmetric function.
    W = w["encoder"].T
    start = x @ W
    z = start[:, None].expand(-1, u.size(1), -1)
    d = ((g - x) @ W)[:, None].expand_as(z)
    path = []
    for a in u.unbind(2):
        t = torch.cat([z, a], -1)
        nxt = (t @ w["first"].T + w["b1"]).tanh() @ w["second"].T + w["b2"]
        if "cross" in w:
            joint = (z.unsqueeze(-1) * z.unsqueeze(-2)).flatten(-2).tanh()
            J = (joint @ w["cross"]).unflatten(-1, (2, -1))
            nxt = nxt + (J * a.unsqueeze(-1)).sum(-2)
        path.append(nxt - z)
        z = nxt
    v = z - start[:, None]
    raw = (v - d).norm(dim=-1)
    gap = raw - raw.amin(1, keepdim=True)
    motion = torch.stack(path, 2)
    size = motion.norm(dim=-1)
    dot = (motion * d[:, :, None]).sum(-1)
    ctx = start[:, None].expand_as(d)
    # Fit absolute costs, then difference against the whole-code winner.
    phi = torch.cat(
        [
            ctx,
            ctx.square(),
            d,
            d.square(),
            v,
            v.square(),
            ctx * v,
            v * d,
            size,
            size.square(),
            dot,
            dot * size,
            torch.stack(
                [
                    raw,
                    gap,
                    gap.square(),
                    v.norm(dim=-1),
                    d.norm(dim=-1),
                    (ctx * d).sum(-1),
                    (v * d).sum(-1),
                    torch.ones_like(raw),
                ],
                -1,
            ),
        ],
        -1,
    )
    return raw, phi


def fit_ridge(phi, y, generator, windows=16):
    # Bootstrap entire episodes. All four members share the same standardization.
    X = phi.double()
    Y = y.double()
    scale = X.square().mean(0).sqrt().clamp_min(0.001)
    X = X / scale
    n = len(X) // windows
    idx = torch.randint(n, (4, n), generator=generator, device=X.device)
    XX = X.view(n, windows, -1)[idx].flatten(1, 2)
    yy = Y.view(n, windows)[idx].flatten(1, 2)
    eye = torch.eye(X.shape[-1], dtype=X.dtype, device=X.device)
    beta = torch.linalg.solve(XX.mT @ XX + 8 * eye, XX.mT @ yy.unsqueeze(-1))
    return (beta.squeeze(-1).T / scale[:, None]).to(phi.dtype)


def fit_scale(raw, pred, j, y):
    ix = torch.arange(len(raw), device=j.device)
    pred = pred[ix, j]
    gap = (raw - raw.amin(1, keepdim=True))[ix, j]
    spread = pred.std(1)
    cut = torch.tensor([0.25, 0.5, 0.75], device=j.device, dtype=gap.dtype)
    q = torch.stack([torch.quantile(t, cut) for t in [gap, spread]])
    bucket = bins(gap, spread, q)
    sq = (y - pred.mean(-1)).square()
    std = torch.stack(
        [
            (
                (sq[bucket == b].sum() + 32 * sq.mean()) / ((bucket == b).sum() + 32)
            ).sqrt()
            for b in range(16)
        ]
    )
    return q, std


def bins(gap, spread, q):
    return (gap[..., None] > q[0]).sum(-1) * 4 + (spread[..., None] > q[1]).sum(-1)


def policies(raw, pred, q, std, levels):
    mu = pred.mean(-1)
    spread = pred.std(-1)
    scale = std[bins(raw - raw.amin(1, keepdim=True), spread, q)]
    unc = (scale.square() + spread.square()).sqrt().clamp_min(1e-6)
    idx = torch.arange(len(raw), device=raw.device)
    base = raw.argmin(1)
    alt = mu.argmin(1)
    gain = mu[idx, base] - mu[idx, alt]
    width = (unc[idx, alt].square() + unc[idx, base].square()).sqrt()
    ratio = gain / width
    actions = {"whole": base, "single": pred[..., 0].argmin(1), "ensemble": alt}
    for t in levels:
        actions[str(t)] = torch.where(ratio > t, alt, base)
    return actions, ratio


def value(mu, j, y, chosen):
    ix = torch.arange(len(j), device=j.device)
    return mu[ix, chosen] + mu.size(1) * (j == chosen) * (y - mu[ix, j])
