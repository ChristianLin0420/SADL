"""Exact feasibility versus analytic two-factor limits, including stationary aliases."""

from pathlib import Path
from itertools import product
import csv, numpy as np
from .solver import solve

O = Path("docs/mh_peira/conditional/predictive")


def save(name, rows):
    with open(O / (name + ".csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run():
    rows = []
    for seed, k, c, eps, init in product(
        [90, 91, 92, 93] + list(range(20)),
        [3, 4, 6],
        [0, 0.25, 0.5, 0.75, 1],
        [0.01, 0.1],
        ["alias", "partial"],
    ):
        Q = np.linalg.qr(np.random.default_rng(63542 + seed).normal(size=(k, k)))[0]
        r, d = Q[:, :2].T
        state = c * r + np.sqrt(1 - c * c) * d
        v0 = d if init == "alias" else np.sqrt(0.96) * d + 0.2 * r
        x = np.sqrt(max(0.0, (v0 @ state) ** 2 - eps))
        limit = 1.0 if c >= x else (c * x + np.sqrt((1 - c * c) * (1 - x * x))) ** 2
        A = np.outer(state, state) - x * x * np.eye(k)
        R = np.outer(r, r)
        lo, hi, w, p = solve(A, R - limit * np.eye(k))
        assert abs(hi) < 1.0e-6 and abs(lo) < 1.0e-6
        assert solve(A, R - (limit - 1.0e-5) * np.eye(k))[0] > -1.0e-8
        assert solve(A, R - (limit + 1.0e-5) * np.eye(k))[1] < 0
        drift = max(
            abs((v0 @ state) ** 2 - ((v0 * f) @ state) ** 2 / ((v0 * f) @ (v0 * f)))
            for f in [0.001, 0.01, 3.0, 10.0, 1000.0]
        )
        rows.append(
            dict(
                seed=seed,
                split="design" if seed >= 90 else "eval",
                width=k,
                overlap=c,
                eps=eps,
                initial=init,
                old=(v0 @ r) ** 2,
                exact=limit,
                found=(w @ r) ** 2,
                error=abs(limit - (w @ r) ** 2),
                gain=limit - (v0 @ r) ** 2,
                upper=hi,
                lower=lo,
                p=p,
                rescale=drift,
            )
        )
    assert max(r["error"] for r in rows) < 1e-6
    save("geometry", rows)
    stress = []
    for dim in [2, 3, 8, 16]:
        for j in range(100):
            z = np.random.default_rng([678, j, dim]).normal(size=(2, dim, dim))
            A, B = z @ z.transpose(0, 2, 1) / dim - 1.1 * np.eye(dim)
            if j == 0:
                A, B = np.diag([1, -1] + [-1] * (dim - 2)), np.diag(
                    [-1, 1] + [-1] * (dim - 2)
                )
            lo, hi, w, p = solve(A, B)
            assert -1e-9 < hi - lo < 1e-7
            stress.append(dict(dim=dim, trial=j, lower=lo, upper=hi, gap=hi - lo, p=p))
    save("brackets", stress)
    print(len(rows), max(r["error"] for r in rows), max(r["gap"] for r in stress))


if __name__ == "__main__":
    run()
