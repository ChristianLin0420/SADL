"""Direct curvature, cross-moment bias and identification checks."""

import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from .eval import ROOT
from .env import sample, radius_for
from .discovery import blocks
from mh_peira_svreg.response import Response


def theory():
    p, q, b, alpha, ridge = 0.90, 0.95, 0.40, 0.10, 0.10
    rows = []
    for h in (0, 1, 5, 10):
        ru = p * (1 - b * b * sum(p ** (2 * i) for i in range(h)))
        s = brentq(
            lambda a: 1
            - p * p
            - b * b
            + alpha * ridge
            - alpha * ridge * ru / (2 * a * a + ridge) ** 2
            + 1
            - 1 / a,
            0.001,
            0.99999,
        )
        for eta in (0.0, 0.01, 0.05, 0.15):
            for tag, t, g in [
                ("object", 0.0, 1.0),
                ("tie", 0.0, 0.0),
                ("tilted", 0.20, 1.0),
                ("incumbent", 0.0, -1.0),
            ]:

                def f(v):
                    a, theta, c, d = v
                    x = theta.cos()
                    y = theta.sin()
                    loss = (
                        a * a * (1 + c * c - 2 * c * (p * x * x + q * y * y))
                        + d * d
                        - 2 * d * a * b * x
                    )
                    return (
                        loss
                        + (1 - a) ** 2
                        + alpha
                        * a
                        * a
                        * (ridge - (ru * x * x + q * y * y) / (2 * a * a + ridge))
                        - eta * (g * y * y + 2 * t * x * y)
                    )

                v = torch.tensor(
                    [s, 0.0, p, b * s], dtype=torch.float64, requires_grad=True
                )
                H = torch.autograd.functional.hessian(f, v)
                grad = torch.autograd.grad(f(v), v)[0]
                D = b * b - 2 * p * (q - p) - alpha * (q - ru) / (2 * s * s + ridge)
                curv = 2 * s * s * D - 2 * eta * g
                delta = torch.tensor([0.0, 0.0001, 0.0, 0.0], dtype=v.dtype)
                fd = float(((f(v + delta) + f(v - delta) - 2 * f(v)) / 1e-8).detach())
                assert abs(fd - curv) < 1e-6 and abs(curv - H[1, 1]) < 1e-9
                assert abs(float(grad[1]) + 2 * eta * t) < 1e-12
                other = H[[0, 2, 3]][:, [0, 2, 3]]
                assert torch.linalg.eigvalsh(other)[0] > 0
                rows.append(
                    dict(
                        history=h,
                        eta=eta,
                        case=tag,
                        scale=s,
                        formula=curv,
                        finite=fd,
                        gradient=float(grad.norm()),
                        radial_block_min=float(torch.linalg.eigvalsh(other)[0]),
                        min_eig=float(torch.linalg.eigvalsh(H)[0]),
                    )
                )
    return pd.DataFrame(rows)


def bias():
    rows = []
    for case in ("scarce", "none", "variable"):
        for s in range(9100, 9116):
            r = radius_for(s, case)
            d = blocks(s, case, r)
            est = Response(d["center"], s)
            # Population reference approximated on a separate simulation, no gradients.
            ref = sample(s, case, r, 71, 256)
            x, a, y, f = est.features(ref)
            avg = f.mean(0)
            resid = (y - np.c_[x, a] @ est.coef) @ est.std
            effect = resid.T @ a / len(a)
            offset = np.linalg.norm(avg - est.center) * np.linalg.norm(effect)
            ka, global_a = est.block(d["a"], [0])
            kb, global_b = est.block(d["b"], [0])
            A, B = ka[0], kb[0]
            self_product = np.linalg.norm(A) ** 2
            cross = (A * B).sum()
            est.center = avg
            ref_a = est.block(d["a"], [0])[0][0]
            ref_b = est.block(d["b"], [0])[0][0]
            rows.append(
                dict(
                    case=case,
                    seed=s,
                    est_center_bias_norm=offset,
                    self_product=self_product,
                    cross=cross,
                    reference_cross=(ref_a * ref_b).sum(),
                    global_response=(global_a * global_b).sum(),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = theory()
    t.to_csv(ROOT / "curvature.csv", index=False)
    print(t.query("case=='object' and history==10"))
    b = bias()
    b.to_csv(ROOT / "bias.csv", index=False)
    print(b.groupby("case").mean(numeric_only=True))
