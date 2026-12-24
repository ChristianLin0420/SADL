"""Budgeted metric game. All bounds are recomputed from feasible players."""

import numpy as np
from scipy.special import softmax


def game(c, D, budget, steps=1500):
    # D is whitened, so the feasible set is PSD under an ordinary trace cap.
    m = len(c)
    d = D.shape[-1]
    F = D.reshape(m, -1)
    best = c.min()
    low = np.zeros((d, d))
    upper = np.inf
    M = low.copy()
    cum = np.zeros(m)
    total = np.zeros(m)
    lr = np.sqrt(2 * np.log(max(2, m)) / steps) / (
        abs(c).max() + budget * np.linalg.norm(F, axis=1).max() + 1e-12
    )
    for k in range(1, steps + 1):
        p = softmax(-lr * cum)
        total += p
        a, V = np.linalg.eigh((p @ F).reshape(d, d))
        A = budget * np.outer(V[:, -1], V[:, -1]) if a[-1] > 0 else np.zeros_like(M)
        M += (A - M) / k
        cum += c + F @ A.ravel()
        if k == 1 or k % 10 == 0:
            b = (c + F @ M.ravel()).min()
            if b > best:
                low = M.copy()
                best = b
            for q in (p, total / k):
                u = q @ c + budget * max(
                    0, np.linalg.eigvalsh((q @ F).reshape(d, d))[-1]
                )
                if u < upper:
                    upper = u
                    lam = q.copy()
            if upper - best <= 0.001:
                break
    assert best <= upper + 1e-7
    return low, lam, best, upper, k


def direct(c, D, budget):
    import scs
    from scipy import sparse

    d = D.shape[-1]
    I, J = np.triu_indices(d)
    # SCS uses lower triangle in column-major order with sqrt(2) scaling.
    Z = D[:, I, J] * np.where(I == J, 1, np.sqrt(2))
    F = np.vstack(
        [
            np.r_[I == J, 0],
            np.c_[-Z, np.ones(len(c))],
            np.c_[-np.eye(len(I)), np.zeros(len(I))],
        ]
    )
    data = dict(
        A=sparse.csc_matrix(F),
        b=np.r_[budget, c, np.zeros(len(I))],
        c=np.r_[np.zeros(len(I)), -1.0],
    )
    sol = scs.solve(
        data,
        dict(l=len(c) + 1, s=[d]),
        verbose=False,
        eps_abs=1e-6,
        eps_rel=1e-6,
        max_iters=10000,
    )
    assert sol["info"]["status"] == "solved", sol["info"]
    return float(sol["x"][-1])


def solve(c, b, w, e, cap, check=False):
    rho = e.shape[-1] / np.square(e).sum(1).mean()
    B = np.eye(e.shape[-1]) + rho * e.T @ e / len(e)
    L = np.linalg.cholesky(B)
    R = np.linalg.inv(L)

    def gram(v):
        a = v @ R.T
        return a[:, :, None] * a[:, None, :]

    D = gram(b) - gram(w)
    tau = rho * 0.10 * cap
    K, p, l, u, steps = game(c, D, tau)
    M = R.T @ K @ R
    assert np.trace(B @ M) <= tau + 1e-7 and np.linalg.eigvalsh(M)[0] > -1e-7
    val, V = np.linalg.eigh(M)

    def gain(M):
        return (b @ M * b).sum(1) - (w @ M * w).sum(1)

    rank = 0
    for r in range(1, 33):
        approx = (V[:, -r:] * val[-r:]) @ V[:, -r:].T
        v = (c + gain(approx)).min()
        if r == 16:
            cut = v
        if not rank and v > 0:
            rank = r
    assert abs((c + gain(M)).min() - l) < 1e-6
    stats = dict(
        lower=l,
        upper=u,
        gap=u - l,
        steps=steps,
        n=len(c),
        min_rank=rank,
        cut16=cut,
        tau=tau,
        rho=rho,
        error_ratio=np.mean((e @ M * e).sum(1)) / cap,
        trace=np.trace(M),
    )
    if check:
        # Small fixed principal restriction, independently solved as a cone program.
        v = D[:32, :6, :6]
        a = c[:32]
        _, _, lo, hi, _ = game(a, v, tau)
        opt = direct(a, v, tau)
        assert lo - 1e-4 <= opt <= hi + 1e-4
        stats.update(test_lower=lo, test_scs=opt, test_upper=hi)
    return M, p, stats
