"""Observed training material and paired simulator branches. Labels stay in evaluation."""

from dataclasses import replace
import numpy as np
from experiments.conditional.contact import CASES
from experiments.linear_dynamics.env import observation_mixing, generate, DynamicsConfig

SETTINGS = {
    **CASES,
    "random3": (3, 0.05, 0.995, 0.2, "standard"),
    "none": (3, 0, 0.995, 0.2, "biased"),
    "variable": (3, 0.05, 0.995, 0.2, "biased"),
}


def sample(s, case, radius, offset, n):
    _, _, phi, bg, _ = SETTINGS[case]
    config = replace(
        DynamicsConfig(),
        burnin=256,
        object_phi=phi,
        noise_phi=bg,
        noise_scale=1.5 * np.sqrt((1 - bg**2) / 0.96),
    )
    d = generate(
        s + offset * 1000000,
        n,
        129,
        radius=radius,
        config=config,
        mixing=observation_mixing(s),
    )
    if case == "variable":
        # Independent switch based on nuisance state, the true object is unchanged.
        y = d["states"]
        old = y[:, :, 4:6].copy()
        for i in range(128):
            y[:, i + 1, 4:6] += (
                0.2 * (y[:, i, 4:6] - old[:, i])
                + 0.9 * (y[:, i, 6:7] > 1.0) * d["actions"][:, i]
            )
        d["observations"] += (y[:, :, 4:6] - old) @ d["mixing"][:, 4:6].T
    return d


def radius_for(seed, case):
    if case == "none":
        return 0.0
    lo, hi = 0.001, 2.0
    table = []
    for _ in range(9):
        r = (lo + hi) / 2
        obs = generate(
            seed + 300000,
            24,
            129,
            radius=r,
            config=DynamicsConfig(burnin=256),
            mixing=observation_mixing(seed),
        )
        rate = obs["contacts"].mean()
        table.append((abs(rate - 0.05), r))
        if rate < 0.05:
            lo = r
        else:
            hi = r
    return min(table)[1]


def advance(s, a, r, noise, case):
    arm = s[..., :2]
    obj = s[..., 2:4]
    bg = SETTINGS[case][3]
    touch = np.linalg.norm(arm - obj, axis=-1, keepdims=True) < r
    distract = bg * s[..., 4:] + noise[..., 4:] * 1.5 * np.sqrt((1 - bg**2) / 0.96)
    if case == "variable":
        distract[..., :2] += 0.9 * (s[..., 6:7] > 1.0) * a
    return np.concatenate(
        [
            0.92 * arm + 0.35 * a + 0.05 * noise[..., :2],
            0.995 * obj + 0.35 * a * touch + 0.01 * noise[..., 2:4],
            distract,
        ],
        -1,
    )


def twins(d, seed, case, eps=0.1):
    """Perturb first command only in both axes. Common innovations for all four paths."""
    g = np.random.default_rng(seed + 50000000)
    x = d["states"][:, :-5].reshape(-1, 8).astype(float)
    gap = np.linalg.norm(x[:, :2] - x[:, 2:4], axis=1) - d["radius"]
    actions = np.stack(
        [d["actions"][:, j : j + 124].reshape(-1, 2) for j in range(5)], 1
    )
    perturb = eps * np.array([[1.0, 0], [-1.0, 0], [0, 1.0], [0, -1.0]])
    u = np.repeat(actions[:, None], 4, axis=1)
    u[:, :, 0] += perturb
    v = np.repeat(x[:, None, :], 4, axis=1)
    oracle = {}
    for j in range(5):
        v = advance(v, u[:, :, j], d["radius"], g.normal(size=(len(x), 1, 8)), case)
        if j in (0, 4):
            oracle[j + 1] = v.copy()
    return (
        d["observations"][:, :-5].reshape(-1, 32),
        u,
        oracle,
        np.where(gap < 0, 0, np.where(gap < 0.25, 1, 2)),
    )
