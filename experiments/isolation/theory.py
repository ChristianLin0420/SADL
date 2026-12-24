"""Stationary restricted example with two independently actuated AR modes."""

import math
import pandas as pd
import torch
from scipy.optimize import brentq
from .identify import E
from mh_peira_svreg.selective import direct
from mh_peira_svreg.isolation import augmented


def check():
    rows = []
    p, q, b = 0.90, 0.92, 0.40
    ridge = 0.1
    alpha = 0.1
    keep = 0.05
    lam = 0.001
    for c in (0.0, 0.18, 0.20, 0.22):
        for name in ("H1", "Hplus", "CPA", "Cplus"):
            h = 0 if name.startswith("H") else 10
            r = p * (1 - b * b * sum(p ** (2 * j) for j in range(h)))
            t = q * (1 - c * c * sum(q ** (2 * j) for j in range(h)))
            S = 2 * torch.diag(torch.tensor([p, q], dtype=torch.double))
            M = S - 2 * torch.diag(torch.tensor([r, t], dtype=torch.double))
            lam_align = 0.1 if name.endswith("plus") else 0.0
            mat = augmented(
                S - M,
                2 * torch.eye(2, dtype=torch.double),
                torch.tensor([[0.0], [1.0]], dtype=torch.double),
                lam_align,
            )
            t += lam_align
            scale = brentq(
                lambda s: 1
                - p * p
                - b * b
                + alpha * ridge
                - alpha * ridge * r / (2 * s * s + ridge) ** 2
                + 1
                - 1 / s,
                0.4,
                0.999999,
                xtol=1e-14,
            )

            def loss(v):
                s, a, w, d, e = v
                x = a.cos()
                y = a.sin()
                W = (s * torch.stack([x, y]))[None]
                predict = (
                    s * s * (1 + w * w - 2 * w * (p * x * x + q * y * y))
                    + d * d
                    + e * e
                    - 2 * s * (d * b * x + e * c * y)
                )
                return (
                    predict
                    + (1 - s) ** 2
                    + alpha * direct(W, mat, 2 * torch.eye(2, dtype=torch.double))
                    + keep * (1 - s * s * y * y / (s * s + lam))
                )

            v = torch.tensor(
                [scale, 0.0, p, scale * b, 0.0], dtype=torch.double, requires_grad=True
            )
            grad = torch.autograd.grad(loss(v), v)[0]
            H = torch.autograd.functional.hessian(loss, v)
            ix = [0, 2, 3, 4]
            A = H[ix][:, ix]
            K = float(H[1, 1] - H[1, ix] @ torch.linalg.solve(A, H[ix, 1]))
            analytic = 2 * scale**2 * (
                b * b
                - c * c
                - 2 * p * (q - p)
                - alpha * (t - r) / (2 * scale**2 + ridge)
            ) - 2 * keep * scale**2 / (scale**2 + lam)

            def profile(a):
                x, y = math.cos(a), math.sin(a)
                return float(
                    loss(
                        torch.tensor(
                            [
                                scale,
                                a,
                                p * x * x + q * y * y,
                                scale * b * x,
                                scale * c * y,
                            ],
                            dtype=torch.double,
                        )
                    )
                )

            eps = 0.0003
            pos = profile(eps) - profile(0)
            neg = profile(-eps) - profile(0)
            fd = (pos + neg) / eps**2
            eig = float(torch.linalg.eigvalsh(A).min())
            assert (
                grad.norm() < 1e-11
                and eig > 0
                and abs(K - analytic) < 1e-10
                and abs(fd - K) < 1e-7
            )
            # Active angular guard, positive boundary allows only inward directions.
            a = math.asin(math.sqrt(0.015))
            directional = (profile(a - eps) - profile(a + eps)) / (2 * eps)
            rows.append(
                dict(
                    model=name,
                    actuator=c,
                    s=scale,
                    r=r,
                    t=t,
                    gradient=grad.norm().item(),
                    nuisance=eig,
                    fixed=float(H[1, 1]),
                    K=K,
                    finite=fd,
                    plus=pos,
                    minus=neg,
                    inward=directional,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = check()
    d.to_csv(E / "theory.csv", index=False)
    print(
        d[
            [
                "actuator",
                "model",
                "gradient",
                "nuisance",
                "fixed",
                "K",
                "finite",
                "inward",
            ]
        ]
        .round(8)
        .to_string(index=False)
    )
