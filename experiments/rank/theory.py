"""A solvable local squared-cost model. Head profiling is explicit."""

import torch
import pandas as pd
import numpy as np
from experiments.use.theory import curvature
from .screen import E


def check():
    rows = []
    base = curvature().query("mode=='pure' and strength==0.05 and h in [0,10]")
    for r in base.itertuples():
        for beta in [0.0, 0.1, 0.2]:
            # Independent standardized modes. Signed action target = beta * A * object.
            # Head predicts w * A * (cos(t) arm + sin(t) object).
            def loss(v):
                t, w = v
                return (
                    0.5 * r.formula * t**2
                    + beta**2
                    - 2 * beta * w * t.sin()
                    + 1.01 * w**2
                )

            x = torch.zeros(2, dtype=torch.double, requires_grad=True)
            H = torch.autograd.functional.hessian(loss, x)
            grad = torch.autograd.grad(loss(x), x)[0].norm().item()
            prof = float(H[0, 0] - H[0, 1] ** 2 / H[1, 1])
            eps = 1e-4
            v = torch.tensor([eps, beta * np.sin(eps) / 1.01], dtype=torch.double)
            fd = float((loss(v) + loss(-v) - 2 * loss(x.detach())) / eps**2)
            assert abs(fd - prof) < 1e-7 and grad < 1e-10 and H[1, 1] > 0
            rows.append(
                dict(
                    history=r.h,
                    beta=beta,
                    gradient=grad,
                    base=r.formula,
                    mixed=float(H[0, 1]),
                    profile=prof,
                    finite=fd,
                    plus=float(loss(v) - loss(x.detach())),
                    minus=float(loss(-v) - loss(x.detach())),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = check()
    d.to_csv(E / "curvature.csv", index=False)
    print(d)
