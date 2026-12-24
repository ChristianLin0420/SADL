"""Goal sign decomposition. All rankers take latent rollouts and encoded offsets."""

import torch


def offsets(diff, U, length):
    raw = diff @ U
    return torch.nn.functional.normalize(raw, dim=-1) * length


def labels(y, d):
    # Candidate-independent centering can be dropped at inference.
    r = d.norm(dim=-1)
    plus = (y - d).norm(dim=-1) - r
    minus = (y + d).norm(dim=-1) - r
    return (plus + minus) / 2, (minus - plus) / 2


def initialize(n, k, seed, device, width=32):
    rng = torch.Generator(device=device).manual_seed(seed)
    # Both models spend k*width parameters on the sign-dependent pathway.
    dim = k * 6 + k * (k + 1) // 2 + 1
    return torch.randn(n, dim + 1 + k, width, device=device, generator=rng) * 0.12


def scores(path, d, p, structured):
    """path = [start, five forecast changes]. Returns even and odd components."""
    k = d.size(-1)
    i, j = torch.triu_indices(k, k, device=d.device)
    features = torch.cat(
        (path, d[..., i] * d[..., j], torch.ones_like(d[..., :1])), dim=-1
    )
    shared = features @ p[:, : features.size(-1)]
    gate = d @ p[:, -k:]
    out = p[:, features.size(-1), :].unsqueeze(1)
    # Same number of hidden evaluations, both signs in a single pass.
    signed = torch.where(structured, 0.0, gate)
    a, b = torch.cat((shared + signed, shared - signed), 1).tanh().chunk(2, 1)
    shift = torch.where(structured, gate, 0.0)
    plus = (a * (out - shift)).sum(-1)
    minus = (b * (out + shift)).sum(-1)
    return (plus + minus) / 2, (minus - plus) / 2


def forecast(m, start, actions):
    z = start
    path = [z]
    for t in range(5):
        z = m.predict(torch.stack((z, z), 2), actions[:, :, t : t + 1]).squeeze(2)
        path.append(z - start)
    return torch.cat(path, -1)


def cost_loss(m, z, obs, act, U, d, structured, stop):
    # 12 logged five-command windows per sequence, all sampled before evaluation.
    z0 = z[:, :, :-5].flatten(1, 2)
    a = act.unfold(2, 5, 1).transpose(-1, -2).flatten(1, 2)
    path = forecast(m, torch.where(stop, z0.detach(), z0), a)
    offset = (d @ U.mT) @ m.encoder.mT
    offset = torch.where(stop, offset.detach(), offset)
    e, b = scores(path, offset, m.cost, structured)
    t, f = labels((obs[:, :, 5:] - obs[:, :, :-5]).flatten(1, 2) @ U, d)
    return ((e - t).square() + (b - f).square()).mean(1)
