"""Readout is diagnostic only. No state label enters model optimization."""

import numpy as np
import torch

from mh_peira_svreg.mh_peira import direct_mh_peira_energy
from mh_peira_svreg.spectral_probes import (
    effective_rank,
    moment_diagnostics,
    distance_correlation,
    jaggedness,
)
from .data import pixels


def ridge(x, y, u, v):
    scale = np.maximum(x.std(0), 1e-8)
    u = (u - x.mean(0)) / scale
    x = (x - x.mean(0)) / scale
    w = np.linalg.solve(x.T @ x + 0.001 * np.eye(x.shape[1]), x.T @ (y - y.mean(0)))
    pred = u @ w + y.mean(0)
    score = 1 - ((pred - v) ** 2).sum(0) / ((v - v.mean(0)) ** 2).sum(0)
    if not np.isfinite(score).all():
        raise ValueError("degenerate probe")
    return score.tolist(), pred


@torch.no_grad()
def features(model, images):
    model.eval()
    rows = []
    for start in range(0, len(images), 256):
        info = model.encode({"pixels": pixels(images[start : start + 256])[:, None]})
        rows.append(
            torch.stack([info["emb"][:, 0], info["h_cls"][:, 0]]).double().cpu().numpy()
        )
    return np.concatenate(rows, axis=1)


def probe(model, bank, final=False):
    _, train, y = bank.probes["train"]
    eps, x, v = bank.probes["test" if final else "val"]
    fit = features(model, train)
    test = features(model, x)
    scores, pred = ridge(fit[0], y, test[0], v)
    z = test[0]
    simple, _ = ridge(y[:, :2], y[:, 2:4], v[:, :2], v[:, 2:4])
    extra, _ = ridge(np.c_[y[:, :2], fit[0]], y[:, 2:4], np.c_[v[:, :2], z], v[:, 2:4])
    report = dict(
        block=float(np.mean(scores[2:4])),
        agent=float(np.mean(scores[:2])),
        projected=scores,
        encoder=ridge(fit[1], y, test[1], v)[0],
        incremental=float(np.mean(extra) - np.mean(simple)),
        pusher_only=simple,
        rank=effective_rank(z),
        block_rho=distance_correlation(z, v[:, 2:4]),
        agent_rho=distance_correlation(z, v[:, :2]),
    )
    if not final:
        seq = torch.from_numpy(z).reshape(-1, 8, 192)
        report.update(
            energy=float(direct_mh_peira_energy(seq, horizons=(1,))),
            **moment_diagnostics(seq, (1,)),
        )
        return report

    def speed(labels):
        return np.linalg.norm(
            np.diff(labels[:, 2:4].reshape(-1, 8, 2), axis=1), axis=-1
        ).flatten()

    cutoff = np.quantile(speed(y), 0.75)
    moving = speed(v) > cutoff
    err = np.linalg.norm((pred - v)[:, 2:4].reshape(-1, 8, 2)[:, 1:], axis=-1).flatten()
    from scipy.spatial import cKDTree

    pairs = cKDTree(v[:, :2]).query_pairs(5.0, output_type="ndarray")
    i, j = pairs.T
    keep = (i // 8 != j // 8) & (np.linalg.norm(v[i, 2:4] - v[j, 2:4], axis=1) > 50.0)
    report.update(
        motion_cutoff=float(cutoff),
        moving_error=float(err[moving].mean()),
        still_error=float(err[~moving].mean()),
        matched_pairs=int(keep.sum()),
        matched_block_error=float(
            np.linalg.norm(
                (pred - v)[i[keep], 2:4] - (pred - v)[j[keep], 2:4], axis=1
            ).mean()
        ),
    )
    return report, dict(
        episode=eps, target=v.reshape(-1, 8, 6), pred=pred.reshape(-1, 8, 6)
    )


def routes():
    """Independent translations with fixed orientation, target and scene."""
    from stable_worldmodel.envs.pusht import PushT

    env = PushT()
    result = {}
    t = np.linspace(0, 1, 101)
    for name in ("agent", "block"):
        images, states = [], []
        env.reset(seed=901)
        for u in t:
            s = np.array([85.0, 256.0, 320.0, 256.0, 0.0, 0.0, 0.0])
            s[1 if name == "agent" else 3] = 150.0 + 212.0 * u
            env._set_state(s)
            state = env._get_obs()
            np.testing.assert_allclose(state[:5], s[:5], atol=1.0e-5)
            if any(
                min(shape.bb.left, shape.bb.bottom) < 8
                or max(shape.bb.right, shape.bb.top) > 503
                for body in (env.agent, env.block)
                for shape in body.shapes
            ):
                raise ValueError("invalid scripted pose")
            states.append(state)
            images.append(env.render())
        result[name] = (np.stack(images), np.stack(states))
    env.close()
    return result


def route_metrics(model, scripted):
    metrics = {}
    for name, (images, states) in scripted.items():
        z = features(model, images)[0]
        dist = np.linalg.norm(np.diff(z, axis=0), axis=1)
        score = jaggedness(z)
        if not (dist.sum() > 0 and np.isfinite(score)):
            raise ValueError("degenerate route")
        metrics[name + "_jag"] = float(score)
        metrics[name + "_length"] = float(dist.sum())
        metrics[name + "_chord"] = float(np.linalg.norm(z[-1] - z[0]))
        metrics[name + "_steps"] = dist.tolist()
    return metrics
