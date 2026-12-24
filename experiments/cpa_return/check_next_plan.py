"""Local algebra checks for the proposed direction. No data, training, or simulator."""

import numpy as np


def policy(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def main():
    rng = np.random.default_rng(327)
    n, k, p, q = 64, 8, 5, 7

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)

    phi = unit(rng.normal(size=(n, q)))
    d = unit(rng.normal(size=(n, k, p)))
    y = rng.integers(2, size=(n, k))
    b = rng.normal(size=(n, k))
    a = policy(b)
    g = np.einsum("nk,nkp->np", a * (y - (a * y).sum(1, keepdims=True)), d)
    M = g.T @ phi / n
    swap = phi.reshape(-1, 2, q)[:, ::-1].reshape(n, q)
    M3 = g.T @ (phi - swap) / (2 * n)
    np.testing.assert_allclose(
        M3, (g[::2] - g[1::2]).T @ (phi[::2] - phi[1::2]) / (2 * n), atol=1e-14
    )
    u, s, v = np.linalg.svd(M, full_matrices=False)
    H = np.outer(u[:, 0], v[0])

    def value(eta, features):
        delta = np.einsum("nkp,pq,nq->nk", d, H, features)
        return (policy(b + eta * delta) * y).sum(1).mean()

    errors = []
    for f, m in [
        (lambda t: value(t, phi), M),
        (lambda t: (value(t, phi) - value(t, swap)) / 2, M3),
    ]:
        slope = (m * H).sum()
        errors.append(abs((f(1e-5) - f(-1e-5)) / 2e-5 - slope))
        for t in np.linspace(0, 1, 101):
            assert f(t) >= f(0) + slope * t - t * t / 2 - 1e-12
    assert max(errors) < 1e-8
    # Three coordinate objectives, all with payoff 1/3 on I/3.
    # The uniform dual mixture has operator norm 1/3. A lone axis fails two.
    G = np.array([np.diag(row) for row in np.eye(3)])
    h = np.eye(3) / 3
    assert np.linalg.norm(h, ord="nuc") <= 1
    np.testing.assert_allclose(
        np.einsum("ijk,jk->i", G, h), np.linalg.norm(G.mean(0), ord=2)
    )
    assert np.min(np.einsum("ijk,jk->i", G, G[0])) == 0
    assert np.linalg.norm((M - M) / 2, ord=2) == 0
    # With y=(0,1), a better soft policy can leave the greedy action unchanged.
    old = policy(np.array([1.0, 0.0]))
    new = policy(np.array([0.9, 0.1]))
    assert new[1] > old[1] and new.argmax() == old.argmax()
    print(
        f"Max finite-difference error {max(errors):.3g}. Checked 202 step inequalities."
    )
    print(f"Greedy action unchanged. Randomized value {old[1]:.4f} to {new[1]:.4f}.")


if __name__ == "__main__":
    main()
