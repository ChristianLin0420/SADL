"""Population checks for a restricted independent model, separate from training."""

import torch
import pandas as pd
from scipy.optimize import brentq
from .targets import ROOT


def curvature():
    p, q, beta, alpha, ridge, lam = 0.90, 0.95, 0.4, 0.1, 0.1, 0.001
    rows = []
    for h in (0, 1, 5, 10):
        ru = p * (1 - beta**2 * sum(p ** (2 * i) for i in range(h)))
        for strength in (0, 0.05, 0.25):
            for mode, offset in (("pure", 0), ("misaligned", 0.2)):
                # A tilted target changes the radial equation as well as angular stationarity.
                s = brentq(
                    lambda v: (
                        1
                        - p * p
                        - beta**2
                        + alpha * ridge
                        - alpha * ridge * ru / (2 * v * v + ridge) ** 2
                        + 1
                        - 1 / v
                        - strength * offset**2 * lam / (v * v + lam) ** 2
                    ),
                    0.001,
                    0.99999,
                )

                def energy(v):
                    scale, t, b, d = v
                    x, y = t.cos(), t.sin()
                    pred = (
                        scale**2 * (1 + b * b - 2 * b * (p * x * x + q * y * y))
                        + d * d
                        - 2 * scale * d * beta * x
                    )
                    peira = scale**2 * (
                        ridge - (ru * x * x + q * y * y) / (2 * scale**2 + ridge)
                    )
                    keep = (
                        1
                        + offset**2
                        - scale**2 * (y + offset * x) ** 2 / (scale**2 + lam)
                    )
                    return pred + (1 - scale) ** 2 + alpha * peira + strength * keep

                v = torch.tensor(
                    [s, 0.0, p, beta * s], dtype=torch.double, requires_grad=True
                )
                H = torch.autograd.functional.hessian(energy, v)
                G = torch.autograd.grad(energy(v), v)[0]
                k0 = (
                    2
                    * s
                    * s
                    * (
                        beta**2
                        - 2 * p * (q - p)
                        - alpha * (q - ru) / (2 * s * s + ridge)
                    )
                )
                k = k0 - 2 * strength * s * s / (s * s + lam) * (1 - offset**2)
                slope = -2 * strength * s * s / (s * s + lam) * offset
                t = torch.tensor([0.0, 1e-4, 0.0, 0.0], dtype=torch.double)
                fd = float(
                    ((energy(v + t) + energy(v - t) - 2 * energy(v)) / 1e-8).detach()
                )
                rest = float(torch.linalg.eigvalsh(H[[0, 2, 3]][:, [0, 2, 3]])[0])
                assert (
                    abs(float(G[1]) - slope) < 1e-11
                    and float(G[[0, 2, 3]].norm()) < 1e-10
                )
                assert (
                    abs(float(H[1, 1]) - k) < 1e-9 and abs(fd - k) < 1e-6 and rest > 0
                )
                rows.append(
                    dict(
                        h=h,
                        mode=mode,
                        s=s,
                        strength=strength,
                        formula=k,
                        finite=fd,
                        gradient=float(G.norm()),
                        radial_block_min=rest,
                        min_eig=float(torch.linalg.eigvalsh(H)[0]),
                        critical=k0 * (s * s + lam) / (2 * s * s),
                        frozen_readout_curvature=k0 if offset == 0 else None,
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = curvature()
    t.to_csv(ROOT / "curvature.csv", index=False)
    print(t.query("h==10").round(6).to_string(index=False))
