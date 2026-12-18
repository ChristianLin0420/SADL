"""Independent post-freeze checks on the ridge and coordinate transformation."""

import torch
import numpy as np
import pandas as pd
from .eval import ROOT as E
from mh_peira_svreg.response import reward


def check():
    rng = np.random.default_rng(210211)
    rows = []
    for i in range(16):
        x = torch.tensor(rng.normal(size=(32, 8)))
        C = x.T @ x / 32
        x = torch.tensor(rng.normal(size=(8, 8)))
        G = (x + x.T) / 2
        w = torch.tensor(rng.normal(size=(8, 3)), requires_grad=True)
        L = reward(w[None], C[None], G[None]).sum()
        grad = torch.autograd.grad(L, w)[0]
        A = torch.linalg.inv(w.T @ C @ w + 0.001 * torch.eye(3, dtype=torch.double))
        B = w.T @ G @ w
        analytic = 2 * (G @ w @ A - C @ w @ A @ B @ A)
        err = float((analytic - grad).detach().abs().max())
        s = 0.9621075979783519
        theta = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
        u = s * torch.stack([theta.cos(), theta.sin()])
        f = (
            -0.15
            * reward(
                u[None, :, None],
                torch.eye(2, dtype=torch.double)[None],
                torch.diag(torch.tensor([0.0, 1.0], dtype=torch.double))[None],
            ).sum()
        )
        d = torch.autograd.grad(f, theta, create_graph=True)[0]
        shift = float(torch.autograd.grad(d, theta)[0])
        assert err < 1e-10 and abs(shift + 0.30 * s * s / (s * s + 0.001)) < 1e-12
        rows.append(dict(index=i, gradient_error=err, curvature_shift=shift))
    pd.DataFrame(rows).to_csv(E / "derivatives.csv", index=False)


if __name__ == "__main__":
    check()
