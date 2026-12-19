"""Full residual linearization with a refitted ridge decoder. Inputs are latent x observation."""

import torch
import numpy as np
from scipy.optimize import minimize


def residual(f, w):
    e, p = torch.linalg.eigh(f.score[0])
    return (e.clamp_min(0).sqrt()[:, None] * p.T) @ f.residual_map(w.T[None])[0]


def program(w, guard, g, b, h, d0, r):
    # Whiten both objective and trust ball. Differentiate the matrix, not
    # a single active singular direction of the guard at the starting point.
    root = h.sqrt()
    vec = lambda x: x.detach().numpy().reshape(-1)
    scale = r / vec(root)
    center = vec(d0) / scale
    slope = vec(g) * scale
    slope /= max(np.linalg.norm(slope), 1e-16)
    normal = vec(b) * scale
    normal /= max(np.linalg.norm(normal), 1e-16)
    maps = []
    for fold in guard.folds:
        f = lambda x: residual(fold, x)
        F = f(w).detach().numpy()
        J = torch.autograd.functional.jacobian(f, w, vectorize=True)
        maps.append((F, J.numpy().reshape(F.size, -1) * scale))

    def margins(x, jac=False):
        result = [-normal if jac else -normal @ x, -2 * x if jac else 1 - x @ x]
        for F, J in maps:
            u, s, v = np.linalg.svd(F + (J @ x).reshape(F.shape), full_matrices=False)
            result.append(
                -np.outer(u[:, 0], v[0]).ravel() @ J if jac else np.sqrt(0.015) - s[0]
            )
        return np.array(result)

    sol = minimize(
        lambda x: slope @ x + 0.5 * ((x - center) ** 2).sum(),
        np.zeros(w.numel()),
        jac=lambda x: slope + x - center,
        method="SLSQP",
        constraints=dict(type="ineq", fun=margins, jac=lambda x: margins(x, True)),
        options=dict(maxiter=100, ftol=1e-10),
    )
    return (
        torch.from_numpy(sol.x * scale).view_as(w),
        bool(sol.success and margins(sol.x).min() >= -1e-8),
        sol.nit,
    )
