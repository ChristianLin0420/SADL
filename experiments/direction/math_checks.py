"""Free-plane Hessian checks, history controls and supplementary certificates."""

import pandas as pd
import numpy as np
import torch
from scipy.optimize import brentq
from .train import E
from .plan import beta, cut, p
from .estimate import U, V, F, A


def points(b, r, common):
    c = p * np.sqrt(b) * common
    d = b - p * p - 0.3 - 0.3 * beta - beta * r
    if c == 0:
        return [0] + ([d / 0.18] if 0 < d < 0.18 else []) + [1]
    slope = lambda x: d - 0.18 * x - c * (1 - 2 * x) / np.sqrt(x * (1 - x))
    t = (1 - np.sqrt(1 - 4 * (c / 0.36) ** (2 / 3))) / 2
    nodes = [1e-12, t, 1 - t, 1 - 1e-12]
    return [
        brentq(slope, x, y, xtol=1e-15)
        for x, y in zip(nodes, nodes[1:])
        if slope(x) * slope(y) < 0
    ]


def chart(b, x, rf, rv, common):
    command = 0.35 * U + np.sqrt(b) * F
    D = (command + p * V).T if common else np.c_[command.T, p * V.T]
    ten = lambda v: torch.as_tensor(v, dtype=torch.double)
    u, v, f, a, y = map(ten, (U, V, F, A, D))
    basis = np.sqrt(1 - x) * f + np.sqrt(x) * v
    off = np.sqrt(1 - x) * v - np.sqrt(x) * f

    def design(j):
        rows = basis + j.reshape(2, 2) @ off
        chol = torch.linalg.cholesky(rows @ rows.T)
        w = torch.cat([u, torch.linalg.solve_triangular(chol, rows, upper=False)])
        return w, torch.cat([w @ a @ w.T, w @ y], 1)

    z = ten(np.zeros(4)).requires_grad_()
    head = design(z)[1].detach()

    def loss(j, B=None):
        w, target = design(j)
        pred = target if B is None else B
        c = w @ (a - rf * f.T @ f - rv * v.T @ v) @ w.T
        h1 = (
            -torch.linalg.solve(
                2 * w @ w.T + 0.1 * torch.eye(4, dtype=w.dtype), c
            ).trace()
            + 0.1 * (w @ w.T).trace()
        )
        return 4 + (pred * (pred - 2 * target)).sum() + 0.1 * h1

    H = torch.autograd.functional.hessian(loss, z, vectorize=True)
    J = torch.autograd.functional.jacobian(
        lambda j: design(j)[1].flatten(), z, vectorize=True
    )
    full = torch.cat(
        [
            torch.cat([H + 2 * J.T @ J, -2 * J.T], 1),
            torch.cat([-2 * J, 2 * torch.eye(len(J), dtype=z.dtype)], 1),
        ],
        0,
    )
    grad = torch.autograd.grad(loss(z), z)[0]
    return (
        loss(z).item(),
        grad.norm().item(),
        *torch.linalg.eigvalsh(H).tolist(),
        torch.linalg.eigvalsh(full)[0].item(),
    )


def checks():
    torch.set_num_threads(1)
    rows = []
    for common in [0, 1]:
        for b in [0.35, 0.395, 0.4, 0.402, 0.406, 0.41, 0.43]:
            for name, (rf, rv) in {
                "H1": (0, 0),
                "mixed": (0.2, 0.2),
                "nuisance": (0.2, 0),
                "object": (0, 0.2),
            }.items():
                for x in points(b, rf - rv, common):
                    rows.append((common, b, name, x, *chart(b, x, rf, rv, common)))
    tab = pd.DataFrame(
        rows, columns="common b history x loss grad e1 e2 e3 e4 joint_min".split()
    )
    assert tab.grad.max() < 1e-9
    tab.to_csv(E / "hessian.csv", index=False)
    paths = []
    for common in [0, 1]:
        for b in [0.35, 0.395, 0.4, 0.402, 0.406, 0.41, 0.43]:
            for name, r in [
                ("H1", 0),
                ("mixed", 0),
                ("nuisance", 0.2),
                ("object", -0.2),
            ]:
                for init in [0, 0.01, 0.4, 1.2]:
                    theta = init
                    for step in range(1601):
                        x = np.sin(theta) ** 2
                        if step % 10 == 0:
                            paths.append((common, b, name, init, step, x))
                        theta -= 0.2 * (
                            (b - p * p - 0.3 - 0.3 * beta - beta * r - 0.18 * x)
                            * np.sin(2 * theta)
                            - 2 * p * np.sqrt(b) * common * np.cos(2 * theta)
                        )
    pd.DataFrame(paths, columns="common b history init step obj".split()).to_csv(
        E / "flows.csv.gz", index=False
    )


def certificate():
    # Post-design sensitivity. Exact iid Gaussian sufficient statistic without allocating n rows.
    grid = np.linspace(0.01, np.arcsin(np.sqrt(cut)), 20001)
    c = p * np.sqrt(0.402)
    d = 0.402 - p * p - 0.3 - 0.3 * beta - 0.2 * beta
    g = (d - 0.18 * np.sin(grid) ** 2) * np.sin(2 * grid) - 2 * c * np.cos(2 * grid)
    # |f''(angle)| <= 2*(|d|+.18)+.18+4*c < 1.
    margin = -g.max() - (grid[1] - grid[0]) / 2
    rows = []
    ns = [2**17, 2**20, 2**22, 2**24]
    for seed in range(16):
        rng = np.random.default_rng(907230 + seed)
        mats = np.load(E / "masks" / f"{seed}.npz")
        t = mats["rotation"]
        o = mats["obs"]
        # 10 normal innovations generating X and H in observed coordinates.
        transform = np.zeros((10, 10))
        transform[:6, :6] = o
        transform[:6, 6:] = np.c_[np.sqrt(0.4) * F.T, 0.5 * V.T] @ t
        transform[6:, 6:] = np.diag([np.sqrt(0.6)] * 2 + [np.sqrt(0.75)] * 2) @ t
        for n in ns:
            L = np.tril(rng.normal(size=(10, 10)), -1) + np.diag(
                np.sqrt(rng.chisquare(n - np.arange(10)))
            )
            cov = transform.T @ L @ L.T @ transform / n
            J = cov[:6, 6:]
            P = (J.T @ J - 0.25 * np.eye(4)) / 0.15
            eps = (
                np.sqrt(10) + np.sqrt(2 * np.log(2 * 16 * len(ns) / 0.05))
            ) / np.sqrt(n)
            err = (1 + np.sqrt(0.4)) * (2 * eps + eps**2)
            rad = (2 * np.sqrt(0.4) + err) * err / 0.15
            for key in [
                "raw",
                "spectral",
                "budget",
                "H1",
                "reverse",
                "oracle",
                "covariance",
            ]:
                mask = t.T @ mats[key] @ t if key != "covariance" else projector_top(P)
                dist = np.linalg.norm(mask - P, 2)
                lower = margin - 2 * beta * 0.4 * np.sqrt(0.4) * (dist + rad)
                rows.append(
                    (
                        seed,
                        n,
                        key,
                        margin,
                        rad,
                        dist,
                        lower,
                        int(lower > 0),
                        np.linalg.norm(P - t.T @ mats["oracle"] @ t, 2),
                    )
                )
    pd.DataFrame(
        rows, columns="seed n method margin radius dist lower passed actual".split()
    ).to_csv(E / "calibration.csv", index=False)


def projector_top(P):
    v = np.linalg.eigh(P)[1][:, -2:]
    return v @ v.T


if __name__ == "__main__":
    checks()
    certificate()
