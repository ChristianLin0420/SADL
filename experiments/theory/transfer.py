"""Empirical, additive, profiled restriction of the archived objective."""

import numpy as np
import pandas as pd
import torch
from .train import E, SEEDS, radii, simulate
from mh_peira_svreg.mh_peira import energy_from_moments
from mh_peira_svreg.theory import energy


def run():
    rows = []
    torch.set_num_threads(1)
    for s, r in zip(SEEDS, radii):
        data = simulate(s, "scarce", r, 406, 128)
        m = data["mixing"].astype(float)
        a = data["actions"].astype(float)
        hist = np.concatenate([a[:, j : j + 118] for j in range(10)], -1).reshape(
            -1, 20
        )
        x = data["observations"][:, 10:-1].reshape(-1, 32).astype(float)
        y = data["observations"][:, 11:].reshape(-1, 32).astype(float)
        cmd = a[:, 10:].reshape(-1, 2)
        n = len(y)
        rx, ry = [hist @ np.linalg.lstsq(hist, z, rcond=None)[0] for z in (x, y)]
        ten = lambda z: torch.as_tensor(z, dtype=torch.double)
        cov = ten(np.c_[x, cmd, y].T @ np.c_[x, cmd, y] / n)
        removed = ten((rx.T @ ry + ry.T @ rx) / n)
        dirs = np.random.default_rng(s).normal(size=(4, 4096))
        dirs = ten(dirs / np.linalg.norm(dirs, axis=0))
        obs = np.vstack((x, y))
        covz = ten(np.cov(obs.T, bias=True))
        mat = ten(np.load(E / "weights" / f"{s}.npz")["signal"][7])
        for name, fraction in [("H1", 0), ("scalar", 0.19), ("CPA", 1), ("CPA+H", 1)]:

            def obj(t):
                w = torch.cat(
                    [
                        ten(m[:, :2].T),
                        t.cos()[:, None] * ten(m[:, 4:6].T)
                        + t.sin()[:, None] * ten(m[:, 2:4].T),
                    ]
                )
                ind = torch.block_diag(w, torch.eye(2, dtype=w.dtype), w)
                v = ind @ cov @ ind.T
                risk = (
                    v[6:, 6:] - v[6:, :6] @ torch.linalg.solve(v[:6, :6], v[:6, 6:])
                ).trace() / 4
                h = v[:4, 6:] + v[6:, :4] - fraction * w @ removed @ w.T
                peira = energy_from_moments(h, v[:4, :4] + v[6:, 6:], 0.1)["energy"]
                sd = ((w @ covz @ w.T @ dirs) * dirs).sum(0).sqrt()
                guard = (1 - sd).relu().square().mean()
                return (
                    risk
                    + guard
                    + 0.1 * peira
                    + 0.1 * (name == "CPA+H") * energy(w, mat)
                )

            t = torch.zeros(2, dtype=torch.double, requires_grad=True)
            g = torch.autograd.grad(obj(t), t)[0]
            B = torch.autograd.functional.hessian(obj, t)
            rows.append(
                dict(
                    seed=s,
                    method=name,
                    grad=g.norm().item(),
                    curv=torch.linalg.eigvalsh(B).min().item(),
                    advantage=(obj(t) - obj(t + np.pi / 2)).item(),
                )
            )
    pd.DataFrame(rows).to_csv(E / "transfer.csv", index=False)


if __name__ == "__main__":
    run()
