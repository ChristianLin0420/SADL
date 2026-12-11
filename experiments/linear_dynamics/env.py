"""Controlled linear/contact dynamics; no labels enter encoder training."""
from dataclasses import asdict, dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class DynamicsConfig:
    arm_phi: float = .92
    arm_action: float = .35
    arm_noise: float = .05
    object_phi: float = .995
    object_action: float = .35
    object_noise: float = .01
    noise_phi: float = .2
    noise_scale: float = 1.5
    observation_noise: float = .05
    burnin: int = 512


def observation_mixing(seed):
    rng = np.random.default_rng(seed + 90909)
    return np.linalg.qr(rng.normal(size=(32, 8)))[0].astype(np.float32)


def generate(seed, episodes, length, *, radius=.35, mixing=None, config=None):
    config = config or DynamicsConfig()
    if episodes < 1 or length < 2 or radius < 0:
        raise ValueError("positive episode count, length>=2 and nonnegative radius required")
    rng = np.random.default_rng(seed)
    mixing = observation_mixing(seed) if mixing is None else mixing
    state = rng.normal(size=(episodes, 8))

    def step(current):
        action = rng.normal(size=(episodes, 2))
        contact = np.linalg.norm(current[:, :2] - current[:, 2:4], axis=-1) < radius
        nxt = np.empty_like(current)
        nxt[:, :2] = config.arm_phi * current[:, :2] + config.arm_action * action + config.arm_noise * rng.normal(size=(episodes, 2))
        nxt[:, 2:4] = config.object_phi * current[:, 2:4] + config.object_action * action * contact[:, None] + config.object_noise * rng.normal(size=(episodes, 2))
        nxt[:, 4:] = config.noise_phi * current[:, 4:] + config.noise_scale * rng.normal(size=(episodes, 4))
        return nxt, action, contact

    for _ in range(config.burnin):
        state, _, _ = step(state)
    states = np.empty((episodes, length, 8), np.float32)
    actions = np.empty((episodes, length - 1, 2), np.float32)
    contacts = np.empty((episodes, length - 1), bool)
    states[:, 0] = state
    for t in range(length - 1):
        state, actions[:, t], contacts[:, t] = step(state)
        states[:, t + 1] = state
    observations = states @ mixing.T + config.observation_noise * rng.normal(size=(episodes, length, 32))
    return dict(states=states, actions=actions, contacts=contacts, observations=observations.astype(np.float32), mixing=mixing, source_seed=seed, radius=radius)


def calibrate_radius(seed, config=None):
    # Calibration episodes belong exclusively to the training source, not held-out data.
    candidates = []
    for radius in np.linspace(.08, .7, 17):
        data = generate(seed + 300000, 32, 257, radius=float(radius), config=config)
        rate = float(data["contacts"].mean())
        candidates.append(dict(radius=float(radius), rate=rate))
    best = min(candidates, key=lambda c: abs(c["rate"] - .05))
    return {**best, "source_seed": seed + 300000, "candidates": candidates, "target": .05}


def make_splits(seed, *, train_episodes=32, eval_episodes=8, length=129, config=None):
    config = config or DynamicsConfig()
    calibration = calibrate_radius(seed, config)
    mixing = observation_mixing(seed)
    result = {"calibration": calibration, "config": asdict(config)}
    for i, name in enumerate(("train", "validation", "probe_fit", "test")):
        result[name] = generate(seed + i * 1000000, train_episodes if name == "train" else eval_episodes, length,
                                radius=calibration["radius"], mixing=mixing, config=config)
    return result


def initial_encoder(seed, latent_dim, mixing, initialization):
    g = torch.Generator().manual_seed(seed + 17000)
    if initialization == "standard":
        w = torch.randn(latent_dim, 32, generator=g)
        return w / w.norm()
    if initialization not in ("biased", "matched_standard"):
        raise ValueError("initialization must be standard, biased, or matched_standard")
    coeff = torch.zeros(latent_dim, 8)
    a, o = torch.randn(latent_dim, 2, generator=g), torch.randn(latent_dim, 2, generator=g)
    arm_share = .99 if initialization == "biased" else .5
    coeff[:, :2], coeff[:, 2:4] = a / a.norm() * np.sqrt(arm_share), o / o.norm() * np.sqrt(1 - arm_share)
    return coeff @ torch.as_tensor(mixing).T


def frequency_splits(seed, omega, *, length=250):
    rng = np.random.default_rng(seed + 7000000)
    mixing = np.linalg.qr(rng.normal(size=(32, 2)))[0].astype(np.float32)
    result = {"calibration": {"frequency": omega}, "config": {"observation_noise": .3}}
    for name, episodes in (("train", 1), ("validation", 4), ("probe_fit", 4), ("test", 4)):
        phases = rng.uniform(0, 2 * np.pi, size=(episodes, 1)) + omega * np.arange(length)
        states = np.stack([np.cos(phases), np.sin(phases)], axis=-1).astype(np.float32)
        obs = states @ mixing.T + .3 * rng.normal(size=(episodes, length, 32))
        result[name] = dict(states=states, observations=obs.astype(np.float32), actions=np.zeros((episodes, length - 1, 2), np.float32), mixing=mixing, contacts=np.zeros((episodes, length - 1), bool), source_seed=seed)
    return result
