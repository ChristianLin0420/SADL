"""Supplementary existence example. Same population law, informative previous command."""

from .train import E
from .pop import d, p, threshold, h
from .sample import cost, Q, U, V
from .dynamics import N
import numpy as np
import pandas as pd


def run():
    tau = np.sqrt(-2 * np.log1p(-p))
    clean = np.random.default_rng(713170).normal(size=(262144, 6))
    c = np.square(clean @ Q).sum(1) <= tau * tau
    stats = []
    for key, r_f, r_v in [
        ("nuisance", 0.45, 0),
        ("independent", 0, 0),
        ("object", 0, 0.72),
    ]:
        for fraction in (0, 0.19, 1):
            dr = d + fraction * 0.1 * (r_v - r_f) / 2.1
            for ratio in (0, 0.5, 1.5):
                theta = 0.01

                def target(a):
                    s, c = np.sin(a), np.cos(a)
                    return np.array(
                        [0.5 + 0.3 * s * s, np.sqrt(0.35) * c, p * s]
                    ), np.array([0.6 * s * c, -np.sqrt(0.35) * s, p * c])

                b = target(theta)[0]
                first = -1
                for j in range(2201):
                    x = np.sin(theta) ** 2
                    if x >= 0.99 and first < 0:
                        first = j
                    t, dt = target(theta)
                    if j in (0, 100, 400, 800, 1600, 2200):
                        w = np.vstack([U, N * np.cos(theta) + V * np.sin(theta)])
                        stats.append(
                            dict(
                                history=key,
                                fraction=fraction,
                                ratio=ratio,
                                step=j,
                                critical=2 * dr / h,
                                curvature=2 * (dr - ratio * d),
                                x=x,
                                first=first,
                                regret=cost(clean @ w.T @ w, Q, c, tau),
                            )
                        )
                    grad = (dr - ratio * d - 0.18 * x) * np.sin(2 * theta) - 2 * dt @ (
                        b - t
                    )
                    theta -= 0.2 * grad
                    b -= 0.4 * (b - t)
    pd.DataFrame(stats).to_csv(E / "history.csv", index=False)


if __name__ == "__main__":
    run()
