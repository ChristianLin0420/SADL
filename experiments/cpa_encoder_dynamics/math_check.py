"""Scalar stability, fixed-head trajectories and independent signal estimates."""

import itertools, csv
from pathlib import Path
import numpy as np

O = Path("docs/mh_peira/conditional/encoder_dynamics")


def table(n, rows):
    with (O / f"{n}.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    out = []
    times = []
    audit = []
    for a, g, r, init, v0 in itertools.product(
        [0.5, 1.0, 2.0], [0.5, 1.0], [0.5, 0.9, 1.0, 1.1, 2.0], [0.0, 0.001], [0.0, 0.5]
    ):
        b = r * np.sqrt(a * g)
        H = np.array([[a, -b], [-b, g]])
        loss = lambda u, v: 0.5 * ((u * v - b) ** 2 + a * u * u + g * v * v)
        grad = lambda u, v: np.array([(u * v - b) * v + a * u, (u * v - b) * u + g * v])
        x = np.array([init, v0])
        fd = np.eye(2) * 1.0e-5
        ge = max(
            abs(
                grad(*x)
                - np.array([loss(*(x + e)) - loss(*(x - e)) for e in fd]) / 2.0e-5
            )
        )
        he = np.abs(H - np.array([grad(*e) - grad(*-e) for e in fd]) / 2.0e-5).max()
        eig, V = np.linalg.eigh(H)
        inc = loss(*(0.01 * V[:, 0])) - loss(0.0, 0.0)
        assert ge < 1.0e-6 and he < 1.0e-6 and ((inc < 0) == (r > 1))
        for i in range(2001):
            if i in [0, 20, 100, 500, 2000]:
                times.append(
                    dict(a=a, g=g, ratio=r, init=init, v0=v0, i=i, u=x[0], v=x[1])
                )
            x -= 0.01 * grad(*x)
        out.append(
            dict(
                alpha=a,
                gamma=g,
                ratio=r,
                init=init,
                v0=v0,
                ge=ge,
                he=he,
                eig=eig[0],
                perturbation=inc,
                final=x[0],
            )
        )
    table("stability", out)
    table("paths", times)
    rows = []
    for a, b, q, lam in itertools.product(
        [0.5, 1.0, 2.0], [0.3, 0.8, 1.5], [0.5, 1.0, 2.0], [0.25, 0.6, 1.0, 3.0]
    ):
        rate = a + lam * q * q
        eq = lam * q * b / rate
        u = 0.0
        t = None
        err = 0.0
        for i in range(3001):
            err = max(err, abs(u - eq * (1 - (1 - 0.01 * rate) ** i)))
            if t is None and u > 0.300000001:
                t = i
            u += 0.01 * (lam * q * b - rate * u)
        assert err < 1.0e-6 and (t is not None) == (eq > 0.300000001)
        rows.append(dict(a=a, b=b, q=q, weight=lam, limit=eq, step=t, max_error=err))
    table("fixed", rows)
    for seed in range(20):
        rng = np.random.default_rng(seed + 5070)
        for sigma, cos in itertools.product([0.0, 0.1, 0.5, 1.0], [0.0, 0.5, 1.0]):
            A = rng.normal(size=(2, 20000, 3)) * sigma
            A[:, :, 0] += 0.2 * cos
            A[:, :, 1] += 0.2 * np.sqrt(1 - cos * cos)
            G = A[:, :, 1:]
            cross = (G[0] * G[1]).sum(1)
            norm = (G[0] ** 2).sum(1)
            audit.append(
                dict(
                    seed=seed,
                    sigma=sigma,
                    cos=cos,
                    true=0.04 * (1 - cos * cos),
                    cross=cross.mean(),
                    norm=norm.mean(),
                    se=cross.std() / np.sqrt(len(cross)),
                )
            )
    table("independence", audit)


if __name__ == "__main__":
    main()
