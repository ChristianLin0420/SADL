"""A four-dimensional SDP for dynamic conditional predictive alignment.
No solver outcome alone qualifies an intervention. Verify actual eigenvalue bounds.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse


def sym(x):
    return 0.5 * (x + x.T)


@dataclass
class Stratum:
    # F^T J, F^T L, V^T J, V^T L in the same history coordinates.
    fj: np.ndarray
    fl: np.ndarray
    vj: np.ndarray
    vl: np.ndarray
    rf: float = 0.0
    rv: float = 0.0
    ej: float = 0.0
    el: float = 0.0

    def __post_init__(self):
        for v in (self.fj, self.fl, self.vj, self.vl):
            if v.shape != (2, 4) or not np.isfinite(v).all():
                raise ValueError("invalid projected moment")
        if not all(
            np.isfinite(x) and x >= 0 for x in (self.rf, self.rv, self.ej, self.el)
        ):
            raise ValueError("invalid uncertainty")
        self.scale = max(
            1e-14,
            np.linalg.norm(self.fj, 2) * np.linalg.norm(self.fl, 2),
            np.linalg.norm(self.vj, 2) * np.linalg.norm(self.vl, 2),
        )

    def matrices(self, m):
        return sym(self.fj @ m @ self.fl.T), sym(self.vj @ m @ self.vl.T)

    def leakage(self):
        return [(self.vj, self.ej), (self.vl, self.el)]

    def audit(self, m):
        a, b = self.matrices(m)
        worst = np.linalg.eigvalsh(a)[0] - self.rf
        contrast = worst - np.linalg.eigvalsh(b)[-1] - self.rv
        leaks = []
        for x, e in self.leakage():
            if np.linalg.norm(x) <= e:
                raise ValueError("no positive protected denominator")
            leaks.append(
                (np.linalg.norm(x @ m) + e * np.linalg.norm(m, 2))
                / (np.linalg.norm(x) - e)
            )
        return dict(
            contrast=float(contrast),
            removal=float(worst),
            margin=float(min(worst, contrast) / self.scale),
            leak=float(max(leaks)),
            mean=float((np.trace(a) - np.trace(b)) / (2 * self.scale)),
        )


def perturbation(q, r, dq, dr):
    return dq * np.linalg.norm(r, 2) + dr * np.linalg.norm(q, 2) + dq * dr


def audit(groups, m):
    if not groups or not np.isfinite(m).all() or np.linalg.norm(m - m.T) > 1e-8:
        raise ValueError("invalid certificate")
    eig = np.linalg.eigvalsh(m)
    rows = [s.audit(m) for s in groups]
    return dict(
        rows=rows,
        margin=min(x["margin"] for x in rows),
        leak=max(x["leak"] for x in rows),
        trace=float(m.trace()),
        lo=float(eig[0]),
        hi=float(eig[-1]),
    )


def certified(a):
    return (
        a["margin"] > 1e-6
        and a["leak"] <= 0.100001
        and a["trace"] <= 2.000001
        and a["lo"] >= -1e-7
        and a["hi"] <= 1.0000001
    )


def pack(x):
    # Clarabel upper triangle in column-major order with sqrt(2) off diagonal.
    return np.array(
        [
            x[i, j] * (1 if i == j else np.sqrt(2))
            for j in range(len(x))
            for i in range(j + 1)
        ]
    )


def unpack(x):
    a = np.zeros((4, 4))
    a[np.tril_indices(4)] = x[:10]
    return (a + a.T) / np.sqrt(2) + np.diag(np.diag(a)) * (1 - np.sqrt(2))


def solve(groups, spectral=False, prior=None):
    import clarabel as c

    if not groups:
        raise ValueError("no strata")
    if any(np.linalg.norm(v) <= e for g in groups for v, e in g.leakage()):
        return np.zeros((4, 4)), dict(status="unsupported")
    # x = [svec(mask), common margin, upper bound on operator norm, b_g...]
    n = 12 + len(groups)
    I = np.eye(n)

    def con(x):
        m = unpack(x)
        t = x[11]
        margin = x[10]
        yield c.NonnegativeConeT(2), np.r_[2 - np.trace(m), 1 - t]
        for a in [m, t * np.eye(4) - m]:
            yield c.PSDTriangleConeT(4), pack(a)
        for b, g in zip(x[12:], groups):
            a, v = g.matrices(m)
            for k in (
                a / g.scale - (b + margin + g.rf / g.scale) * np.eye(2),
                (b - g.rv / g.scale) * np.eye(2) - v / g.scale,
                a / g.scale - (margin + g.rf / g.scale) * np.eye(2),
            ):
                yield c.PSDTriangleConeT(2), pack(k)
            for z, e in g.leakage():
                norm = np.linalg.norm(z)
                yield c.SecondOrderConeT(9), np.r_[
                    0.1 * (norm - e) - e * t, (z @ m).ravel()
                ] / norm

    def rhs(x):
        return np.concatenate([v for _, v in con(x)])

    base = rhs(np.zeros(n))
    A = np.stack([base - rhs(v) for v in I], 1)
    cones = [k for k, _ in con(np.zeros(n))]
    obj = -I[10]
    if spectral:
        # Compare the largest average trace contrast with the same safety floor.
        def value(m):
            return np.mean(
                [
                    (np.trace(a) - np.trace(v)) / (2 * g.scale)
                    for g in groups
                    for a, v in [g.matrices(m)]
                ]
            )

        obj = -np.array([value(unpack(w)) for w in I])
        A = np.vstack([A, -I[10]])
        base = np.r_[base, -2e-6]
        cones.append(c.NonnegativeConeT(1))
    cfg = c.DefaultSettings()
    cfg.verbose = False
    cfg.max_iter = 300
    cfg.max_threads = 1
    cfg.tol_gap_abs = cfg.tol_gap_rel = cfg.tol_feas = 1e-9

    def run(P, q, A, b, cones):
        return c.DefaultSolver(
            sparse.csc_matrix(P), q, sparse.csc_matrix(A), b, cones, cfg
        ).solve()

    sol = run(np.zeros((n, n)), obj, A, base, cones)
    status = str(sol.status)
    if status not in ("Solved", "AlmostSolved"):
        return np.zeros((4, 4)), dict(status=status)
    score = float(obj @ sol.x)
    # Secondary optimization only within numerical tolerance of the optimum.
    if prior is None:
        prior = np.zeros((4, 4))
    alt = run(
        np.diag(np.r_[np.ones(10), np.zeros(n - 10)]),
        np.r_[-pack(prior), np.zeros(n - 10)],
        np.vstack([A, obj]),
        np.r_[base, score + 1e-8],
        cones + [c.NonnegativeConeT(1)],
    )
    use = str(alt.status) in ("Solved", "AlmostSolved")
    m = unpack(alt.x if use else sol.x)
    out = audit(groups, m)
    if (
        out["lo"] < -1e-7
        or out["hi"] > 1.0000001
        or out["leak"] > 0.100001
        or out["trace"] > 2.000001
    ):
        return np.zeros((4, 4)), dict(status="primal_violation", audit=out)
    return m, dict(status=status, objective=-score, tie=str(alt.status), audit=out)


def guard_radius(n, checks, alpha=0.05):
    return float(np.sqrt(2 * np.log(checks / alpha) / n))


def center(y):
    return y - y.mean(axis=-1, keepdims=True)


def estimate_guard(candidate, reference, checks=100):
    d = np.asarray(candidate) - np.asarray(reference)
    if d.ndim != 1 or not np.isfinite(d).all() or abs(d).max() > 1.000001:
        raise ValueError("bounded risks required")
    return dict(
        mean=float(d.mean()), upper=float(d.mean() + guard_radius(len(d), checks))
    )
