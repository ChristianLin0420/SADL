"""Occupied-coordinate phase map. CPU float64, independent of the contact study."""

from pathlib import Path
import csv
import numpy as np
import sys

P, LAM = 0.9, 0.1


def coefficient(q, beta, history, alpha, method):
    # iid noise and commands, unit variance. The regression uses only past commands.
    lags = np.array([1, 2, 4, 8]) if method == "MH" else np.array([1])
    remaining = 1 - beta**2 * sum(P ** (2 * j) for j in range(history))
    ru = np.mean(P**lags) * remaining
    ro = np.mean(q**lags)
    # F_s/2 is negative below the positive root and positive above it
    left, right = 0.0, 2.0
    for _ in range(60):
        mid = (left + right) / 2
        value = mid * (
            1
            - P**2
            - beta**2
            + alpha * LAM
            - alpha * LAM * ru / (2 * mid**2 + LAM) ** 2
        ) - max(1 - mid, 0.0)
        if value > 0:
            right = mid
        else:
            left = mid
    s = (left + right) / 2
    kappa = (
        2 * s * s * (beta**2 - 2 * P * (q - P) - alpha * (ro - ru) / (2 * s * s + LAM))
    )
    return s, kappa, ru, ro


def empirical(f, n=4096):
    # IID stationary histories, not overlapping sliding windows. Estimate full
    # angular curvature at the population parameter, retaining finite-sample tilt.
    for seed in range(40):
        rng = np.random.default_rng(7100 + seed)
        actions = rng.normal(size=(n, 16))
        p, q, beta, alpha = P, 0.95, 0.4, 0.2
        u = rng.normal(size=n)
        for a in actions.T:
            u = p * u + beta * a + np.sqrt(1 - p * p - beta * beta) * rng.normal(size=n)
        o, a = rng.normal(size=(2, n))
        un = p * u + beta * a + np.sqrt(1 - p * p - beta * beta) * rng.normal(size=n)
        on = q * o + np.sqrt(1 - q * q) * rng.normal(size=n)
        for history in (0, 1, 2, 4, 8, 9, 10, 16):
            s, k, _, _ = coefficient(q, beta, history, alpha, "CPA")
            w = actions[:, 16 - history :]
            Q = np.linalg.qr(w, mode="reduced")[0]

            def loss(theta):
                c, t = np.cos(theta), np.sin(theta)
                x = s * (u * c + o * t)
                y = s * (un * c + on * t)
                noise = (x @ x + y @ y) / n
                xy = (x @ y - (x @ Q) @ (Q.T @ y)) / n
                pred = np.mean((y - p * x - s * beta * a) ** 2)
                return (
                    pred
                    + max(1 - np.std(x), 0.0) ** 2
                    + alpha * (LAM * noise / 2 - xy / (noise + LAM))
                )

            h = 0.0001
            f.writerow(
                [
                    seed + 7100,
                    history,
                    k,
                    (loss(h) - loss(-h)) / (2 * h),
                    (loss(h) - 2 * loss(0) + loss(-h)) / h**2,
                ]
            )


def main(dest):
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "map.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "method",
                "alpha",
                "q",
                "beta",
                "history",
                "scale",
                "kappa",
                "numerical",
                "theta_end",
            ]
        )
        for q in np.linspace(0.901, 0.999, 29):
            for beta in np.linspace(0, 0.43, 31):
                for method in ("SV", "H1", "MH", "CPA"):
                    for alpha in ([0.0] if method == "SV" else [0.03, 0.1, 0.2, 0.3]):
                        history = 10 if method == "CPA" else 0
                        s, k, ru, ro = coefficient(q, beta, history, alpha, method)

                        def value(theta):
                            c, t = np.cos(theta), np.sin(theta)
                            return (
                                s
                                * s
                                * (
                                    1
                                    + P**2
                                    + beta**2
                                    - 2 * P * (P * c * c + q * t * t)
                                    - 2 * beta**2 * c
                                    + alpha
                                    * (
                                        LAM
                                        - (ru * c * c + ro * t * t) / (2 * s * s + LAM)
                                    )
                                )
                                + max(1 - s, 0) ** 2
                            )

                        fd = 2 * (value(0.0002) - value(0)) / 0.0002**2
                        assert abs(fd - k) < 2e-7
                        # 200 actual angular GD steps with other parameters fixed.
                        theta = 0.001
                        import math

                        for _ in range(200):
                            c, t = math.cos(theta), math.sin(theta)
                            theta -= (
                                0.05
                                * 2
                                * s
                                * s
                                * t
                                * (
                                    beta**2
                                    - 2 * P * (q - P) * c
                                    - alpha * c * (ro - ru) / (2 * s * s + LAM)
                                )
                            )
                        writer.writerow(
                            [method, alpha, q, beta, history, s, k, fd, theta]
                        )
    with (dest / "empirical.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["seed", "history", "population", "tilt", "curvature"])
        empirical(writer)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
