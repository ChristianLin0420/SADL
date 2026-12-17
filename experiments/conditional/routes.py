"""Displacement readout for one independently moving body, with fixed other body."""

import numpy as np
import torch
from experiments.pusht_extension.stimuli import scenes
from experiments.pusht.data import pixels


def routes(task):
    if task == "pusht":
        grid = scenes()
        return [
            (key, grid[key][0], grid[key][1][:, :, j : j + 2])
            for key, j in [("agent", 0), ("block", 2)]
        ]
    grid = []
    for key, j in [("cube", 0), ("arm", 3)]:
        with np.load("runs/cube/" + key + "_routes.npz") as data:
            other = 3 - j
            assert (
                np.max(np.ptp(data["states"][:, :, other : other + 3], axis=1)) < 1e-8
            )
            grid.append(
                (
                    key,
                    data["images"].reshape(-1, 224, 224, 3),
                    data["states"][:, :, j : j + (2 if j == 0 else 3)],
                )
            )
    return grid


@torch.no_grad()
def motion(net, task, h, y):
    net.eval()
    f = net.projector(h.flatten(0, 1)).cpu().numpy().astype(float)
    y = y.reshape(len(f), -1)
    mu, sd = f.mean(0), f.std(0).clip(1e-8)
    x = (f - mu) / sd
    w = (
        np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean(0)))
        / sd[:, None]
    )
    result = {}
    for key, images, target in routes(task):
        feature = (
            torch.cat(
                [
                    net.encode({"pixels": pixels(batch)[:, None]})["emb"][:, 0]
                    for batch in np.array_split(images, 8)
                ]
            )
            .cpu()
            .numpy()
            .astype(float)
        )
        j = {"cube": 0, "arm": 3, "agent": 2, "block": 0}[key]
        pred = (feature @ w[:, j : j + target.shape[-1]]).reshape(target.shape)
        delta = target - target[:, :1]
        err = np.linalg.norm(pred - pred[:, :1] - delta, axis=(1, 2)) / np.linalg.norm(
            delta, axis=(1, 2)
        )
        assert err.shape == (24,) and np.isfinite(err).all()
        result[key] = err.tolist()
    return result
