"""Only whole episodes enter a split. Train-side extra folds contain no labels for optimization."""

from dataclasses import replace
import numpy as np
from experiments.conditional.contact import CASES, data
from experiments.linear_dynamics.env import generate, DynamicsConfig


def sample(d, seed, case, offset, n):
    _, _, phi, bg, _ = CASES[case]
    cfg = replace(
        DynamicsConfig(),
        burnin=256,
        object_phi=phi,
        noise_phi=bg,
        noise_scale=1.5 * np.sqrt((1 - bg**2) / 0.96),
    )
    tr = d["train"]
    return generate(
        seed + offset * 1000000,
        n,
        129,
        radius=tr["radius"],
        config=cfg,
        mixing=tr["mixing"],
    )


def dataset(args):
    seed, case, part = args
    d = data(seed, case, part)
    d["guards"] = sample(d, seed, case, 4, 64)
    return d


def ceilings(d, part, target, rank):
    x = d[part]["observations"].reshape(-1, 32).astype(float)
    y = d[part]["states"].reshape(-1, 8)[:, :4].astype(float)
    x -= x.mean(0)
    y -= y.mean(0)
    y /= np.linalg.norm(y, axis=0)
    u = x @ target
    h = x.T @ y
    gram = h.T @ np.linalg.solve(x.T @ x, h)
    base = (y.T @ u) @ np.linalg.pinv(u.T @ u) @ (u.T @ y)
    left = np.linalg.eigvalsh((gram - base)[2:, 2:])
    upper = (np.trace(base[2:, 2:]) + left[::-1][: 3 - rank].sum()) / 2
    t = np.linspace(0, 4, 4001)
    f = np.sqrt(np.stack((t, t, np.ones_like(t), np.ones_like(t)), 1))
    return (
        upper,
        np.linalg.eigvalsh(f[:, :, None] * gram * f[:, None, :])[:, 1:].sum(1) / 2,
    )
