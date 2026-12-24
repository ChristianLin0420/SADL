"""Primal and dual checks on a toy matched pair only. No visual fitting."""

import numpy as np


def bounds(offset, differences, budget, M, weights, B):
    # m_i(M) = offset_i + <M, differences_i>.
    assert np.allclose(M, M.T) and np.linalg.eigvalsh(M)[0] >= -1e-10
    assert (weights >= 0).all() and np.isclose(weights.sum(), 1)
    assert np.trace(M @ B) <= budget + 1e-10
    lower = np.min(offset + np.einsum("ij,kij->k", M, differences))
    L = np.linalg.cholesky(B)
    mixed = np.einsum("k,kij->ij", weights, differences)
    T = np.linalg.solve(L, mixed)
    T = np.linalg.solve(L, T.T).T
    upper = weights @ offset + budget * max(0, np.linalg.eigvalsh(T)[-1])
    return lower, upper


def toy(extended):
    # Both states get the same host. The successful action is a = pose.
    # Baseline scores for a = +1 and -1 are 0 and -.4.
    def d(x, a):
        return np.array([a, -1.0, x * a])[: 2 + extended]

    def gram(x, a):
        return np.outer(d(x, a), d(x, a))

    D = np.array([gram(x, -x) - gram(x, x) for x in [1, -1]])
    c = np.array([0.4, -0.4])
    w = (
        np.array([0, 1, 1]) / np.sqrt(2)
        if extended
        else np.array([1, -1]) / np.sqrt(10)
    )
    return bounds(c, D, 1, np.outer(w, w), np.array([0.5, 0.5]), np.eye(len(w)))


def check():
    small, large = toy(False), toy(True)
    np.testing.assert_allclose(small, [0, 0], atol=1e-12)
    np.testing.assert_allclose(large, [1.6, 2], atol=1e-12)
    print("Toy only. Restricted bounds", small, "extended bounds", large)
    rng = np.random.default_rng(404)
    for _ in range(200):
        d = 6
        A = rng.normal(size=(d, d))
        B = A.T @ A + np.eye(d)
        W = rng.normal(size=(d, d))
        M = W.T @ W
        M /= np.trace(B @ M)
        x, y = rng.normal(size=(2, 10, d))
        D = np.einsum("ki,kj->kij", x, x) - np.einsum("ki,kj->kij", y, y)
        a, b = bounds(rng.normal(size=10), D, 1, M, rng.dirichlet(np.ones(10)), B)
        assert a <= b + 1e-10
        e, V = np.linalg.eigh(M)
        Mr = (V[:, -2:] * e[-2:]) @ V[:, -2:].T
        shift = abs(np.einsum("ij,kij->k", M - Mr, D))
        assert (
            shift <= e[-3] * (np.square(x).sum(1) + np.square(y).sum(1)) + 1e-10
        ).all()
    print("200 weak-duality and rank-tail checks passed")


if __name__ == "__main__":
    check()
