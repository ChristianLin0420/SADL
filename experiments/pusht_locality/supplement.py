"""Fixed descriptive probes for frozen endpoints. No model selection."""

from scipy.stats import spearmanr
import numpy as np
from .diagnose import base


def frame_pairs(n):
    rng = np.random.default_rng(77304)
    i = rng.integers(0, n, 20000)
    j = ((i // 8 + rng.integers(1, n // 8, len(i))) % (n // 8)) * 8 + rng.integers(
        0, 8, len(i)
    )
    assert (i // 8 != j // 8).all()
    return i, j


def distances(states):
    i, j = frame_pairs(len(states))
    d = states[i] - states[j]
    th = np.arctan2(states[:, 4], states[:, 5])
    angle = np.angle(np.exp(1j * (th[i] - th[j]))) * 180 / np.pi
    return dict(
        full=np.linalg.norm(np.c_[d[:, :4], angle], axis=1),
        agent=np.linalg.norm(d[:, :2], axis=1),
        block=np.linalg.norm(d[:, 2:4], axis=1),
        angle=np.abs(angle),
    )


def commands(bank, name):
    eps = bank.probes[name][0]
    start = bank.offset[eps] + (bank.lengths[eps] - 40) // 2
    raw = np.stack([bank.file["action"][s : s + 35] for s in start])
    assert np.isfinite(raw).all()
    return ((raw - bank.info["mean"]) / bank.info["std"]).reshape(-1, 10)


def inverse(x, pair):
    t = x.reshape(-1, 8, x.shape[-1])
    inp = np.concatenate([t[:, :-1], t[:, 1:]], -1) if pair else t[:, :-1]
    return inp.reshape(-1, inp.shape[-1])


def r2(x, y, z, v, reg=1.0):
    pred = (z - x.mean(0)) @ base.fit(x, y, reg) + y.mean(0)
    return 1 - ((v - pred) ** 2).sum(0) / ((v - v.mean(0)) ** 2).sum(0)


def rbf(x, z):
    # Fixed radial basis dictionary, centered and scaled using training data.
    mu = x.mean(0)
    sd = x.std(0).clip(1e-8)
    x, z = (x - mu) / sd, (z - mu) / sd
    centers = x[np.random.default_rng(3378).choice(len(x), 512, replace=False)]

    def embed(u):
        sq = (u * u).sum(1)[:, None] + (centers * centers).sum(1) - 2 * (u @ centers.T)
        return np.exp(-sq.clip(0) / (2 * x.shape[1]))

    return embed(x), embed(z)


def extra(train, test, bank):
    y = bank.probes["train"][2]
    v = bank.probes["test"][2]
    a, b = [commands(bank, name) for name in ("train", "test")]
    costs = distances(v)
    i, j = frame_pairs(len(v))
    metrics = {}
    for site, x, z in zip("ZH", train, test):
        d = np.linalg.norm(z[i] - z[j], axis=1)
        for name, cost in costs.items():
            metrics[site + "_rho_" + name] = float(spearmanr(d, cost).statistic)
        for factor, other in [("agent", "block"), ("block", "agent")]:
            mask = costs[other] <= np.quantile(costs[other], 0.1)
            metrics[site + "_rho_near_" + factor] = float(
                spearmanr(d[mask], costs[factor][mask]).statistic
            )
        f, g = rbf(x, z)
        score = r2(f, y, g, v)
        for name, sl in base.GROUPS.items():
            metrics[site + "_rbf_" + name] = float(score[sl].mean())
        for pair, k in [(False, "start"), (True, "pair")]:
            metrics[site + "_inv_" + k] = float(
                r2(inverse(x, pair), a, inverse(z, pair), b, 100.0).mean()
            )
        metrics[site + "_inv_gain"] = (
            metrics[site + "_inv_pair"] - metrics[site + "_inv_start"]
        )
    assert np.isfinite(list(metrics.values())).all()
    return metrics
