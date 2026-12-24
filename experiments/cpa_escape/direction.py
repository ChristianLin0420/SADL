"""Nuclear-ball maximin direction by column generation, with primal and dual bounds."""

import numpy as np
from scipy.optimize import linprog


def atom(m):
    u, s, v = np.linalg.svd(m, full_matrices=False)
    return np.outer(u[:, 0], v[0]), s[0]


def payoff(M, h):
    return (M * h).sum((1, 2))


def solve(M, tol=1e-8, limit=128):
    M = np.asarray(M, dtype="d")
    n = len(M)
    scale = max(np.linalg.norm(M), 1e-13)
    M = M / scale
    atoms = [np.zeros_like(M[0])]
    vals = [np.zeros(n)]
    w = np.ones(n) / n
    upper = np.inf
    best = -np.inf
    for it in range(limit):
        a, s = atom(np.einsum("i,ijk->jk", w, M))
        upper = min(upper, s)
        atoms.append(a)
        vals.append(payoff(M, a))
        # min t s.t. every atom value at w <= t. Dual marginals give the
        # convex mixture of atoms, including zero, even at a tied top singular value.
        res = linprog(
            np.r_[np.zeros(n), 1],
            A_ub=np.c_[np.stack(vals), -np.ones(len(vals))],
            b_ub=np.zeros(len(vals)),
            A_eq=np.r_[np.ones(n), 0][None],
            b_eq=[1.0],
            bounds=[(0, None)] * n + [(None, None)],
            method="highs-ds",
            options={
                "dual_feasibility_tolerance": 1e-9,
                "primal_feasibility_tolerance": 1e-9,
            },
        )
        if not res.success:
            raise RuntimeError(res.message)
        w = res.x[:n].clip(0)
        w /= w.sum()
        alpha = (-res.ineqlin.marginals).clip(0)
        alpha /= alpha.sum()
        gain = (alpha @ np.stack(vals)).min()
        if gain > best:
            H = sum(c * k for c, k in zip(alpha, atoms) if c > 0)
            best = gain
        if upper - best <= tol:
            break
    low = payoff(M, H).min() * scale
    gap = max(0, upper * scale - low)
    if gap > 1e-6 or np.linalg.norm(H, ord="nuc") > 1.000001:
        raise RuntimeError((low, upper * scale, gap))
    return H, dict(
        lower=low,
        upper=upper * scale,
        gap=gap,
        iterations=it + 1,
        rank=np.linalg.matrix_rank(H, tol=1e-7),
    )


def check():
    rng = np.random.default_rng(20071)
    m = np.eye(3)
    mats = [np.array([np.diag(r) for r in m]), np.array([m, -m]), np.stack([m[:1]] * 3)]
    truth = [1 / 3, 0, 1]
    for i in range(25):
        mats.append(rng.normal(size=(3, 8, 11)))
    info = []
    for i, G in enumerate(mats):
        H, d = solve(G)
        if i < 3:
            np.testing.assert_allclose(d["lower"], truth[i], atol=1e-7)
        assert d["rank"] <= len(G) and d["lower"] >= -1e-7
        np.testing.assert_allclose(payoff(G, H).min(), d["lower"], atol=1e-10)
        info.append(d)
    return info


if __name__ == "__main__":
    print(check()[:3])
