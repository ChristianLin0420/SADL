"""Upper bound over ALL PSD masks by an independent dual witness.

The numerical optimizer only proposes weights. Verify using exact rational
arithmetic on the archived binary64 projected moments, with leakage dropped.
"""

from fractions import Fraction as F
import numpy as np


def propose(groups):
    import clarabel as c
    from scipy.sparse import csc_matrix
    from mh_peira_svreg.dynamic import pack

    n = 1 + 9 * len(groups)

    def cone(z):
        stack = []
        coefficient = np.zeros((4, 4))
        mass = []
        gaps = []
        for g, w in zip(groups, z[1:].reshape(-1, 3, 3)):
            a, b, d = [np.array([[i, k], [k, j]]) for i, j, k in w]
            stack.extend([a, b, d])
            mass.append(np.trace(a + d))
            gaps.append(np.trace(a - b))
            coefficient += (g.fl.T @ (a + d) @ g.fj - g.vl.T @ b @ g.vj) / g.scale
        yield c.ZeroConeT(1 + len(gaps)), np.r_[sum(mass) - 1, gaps]
        for x in stack:
            yield c.PSDTriangleConeT(2), pack(x)
        yield c.PSDTriangleConeT(4), pack(
            z[0] * np.eye(4) - (coefficient + coefficient.T) / 2
        )

    def fun(z):
        return np.concatenate([v for _, v in cone(z)])

    b = fun(np.zeros(n))
    eye = np.eye(n)
    mat = np.stack([b - fun(e) for e in eye], 1)
    cfg = c.DefaultSettings()
    cfg.verbose = False
    cfg.max_threads = 1
    cfg.tol_gap_abs = cfg.tol_gap_rel = cfg.tol_feas = 1e-10
    sol = c.DefaultSolver(
        csc_matrix((n, n)),
        eye[0],
        csc_matrix(mat),
        b,
        [g for g, _ in cone(np.zeros(n))],
        cfg,
    ).solve()

    def factor(row):
        i, j, k = row
        e, q = np.linalg.eigh([[i, k], [k, j]])
        return np.rint(1e12 * q * np.sqrt(e.clip(min=0))).astype(np.int64)

    return str(sol.status), [
        [factor(v).tolist() for v in triple]
        for triple in np.array(sol.x[1:]).reshape(-1, 3, 3)
    ]


def verify(rows, factors):
    # Input floats are interpreted exactly, as dyadic rational numbers.
    def gram(q):
        q = np.array(q, dtype=object)
        return q @ q.T

    c = np.zeros((4, 4), dtype=object)
    total = 0
    assert len(rows) == len(factors)
    for row, f in zip(rows, factors):
        a, b, d = map(gram, f)
        if b.trace() == 0:
            b = np.array([[1, 0], [0, 0]], dtype=object)
        b = b * F(a.trace(), b.trace())
        assert a.trace() == b.trace()
        total += (a + d).trace()
        fj, fl, vj, vl = [
            np.vectorize(F, otypes=[object])(row[k]) for k in ("fj", "fl", "vj", "vl")
        ]
        c += (fl.T @ (a + d) @ fj - vl.T @ b @ vj) / F(row["scale"])
    assert total > 0
    c = (c + c.T) / int(2 * total)
    eig = np.linalg.eigvalsh(c.astype(float))

    def pd(t):
        h = np.eye(4, dtype=int) * t - c
        for i in range(4):
            if h[0, 0] <= 0:
                return False
            h = h[1:, 1:] - np.outer(h[1:, 0], h[0, 1:]) / h[0, 0]
        return True

    # Rational Schur complements prove C < tI. No reliance on solver tolerance.
    t = F(0)
    if not pd(t):
        for i in range(-14, 1):
            t = F(float(eig[-1] + 10.0**i))
            if pd(t):
                break
        assert pd(t)
    exact = max(F(0), 2 * t)
    # Include 1e-7 PSD slack and 1e-6 trace slack in the numerical check.
    e = F(1, 10**7)
    relaxed = max(F(0), t) * (2 + F(1, 10**6) + 4 * e) - e * c.trace()
    return dict(
        eigen=eig.tolist(),
        t=str(t),
        upper=float(exact),
        strict_nonpositive=bool(t <= 0),
        relaxed_upper=float(relaxed),
        below_threshold=bool(relaxed <= F(1, 10**6)),
    )


def witness(groups):
    status, factors = propose(groups)
    rows = [
        {
            **{k: getattr(g, k).tolist() for k in ["fj", "fl", "vj", "vl"]},
            "scale": float(g.scale),
        }
        for g in groups
    ]
    return dict(status=status, rows=rows, factors=factors, **verify(rows, factors))


if __name__ == "__main__":
    from mh_peira_svreg.dynamic import Stratum

    u, v = np.eye(4)[:2], np.eye(4)[2:]
    assert witness([Stratum(u, u, v, v)])["upper"] >= 1
    assert witness([Stratum(u, u, u, u)])["below_threshold"]
    assert witness([Stratum(u, -u, v, v), Stratum(v, -v, u, u)])["strict_nonpositive"]
    print("witness tests passed")
