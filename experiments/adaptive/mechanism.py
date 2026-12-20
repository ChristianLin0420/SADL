"""Full-covariance separation witness, signed anchors and transverse checks."""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq
from .transfer import E
from experiments.direction.plan import p, beta, cut

U, V, F = np.split(np.eye(6), 3)
Q = (U - V).T / np.sqrt(2)
A = np.diag([0.5, 0.5, 0.8, 0.8, 0.5, 0.5])
J = 0.55 * F.T + 0.25 * V.T
L = 0.32 * F.T - 0.32 * 0.25 / 0.55 * V.T
gain = 0.55 * 0.32 + 0.25 * 0.32 * 0.25 / 0.55


def margin(b, rf=0, rv=0, t=0):
    a = np.sqrt(b) * np.cos(t) - 0.35 * np.sin(t)
    c = p * a
    d = a * a - p * p - 0.30 - beta * (0.3 + rf * np.cos(t) ** 2 - rv)
    x = (1 - np.sqrt(1 - 4 * (c / 0.36) ** (2 / 3))) / 2
    return d - 0.18 * x - c * (1 - 2 * x) / np.sqrt(x * (1 - x))


target = np.array([0.04, 0.12])
asym = np.array(
    [brentq(lambda b: margin(b) - beta * gain * u, 0.39, 0.41) for u in target]
)


def design(case):
    if case == "sym":
        j = np.c_[np.sqrt(0.4) * F.T, 0.5 * V.T]
        return np.array([0.402, 0.402]), j, A @ j
    return asym + (0.003 if case == "shift" else 0), J, L


def law(case):
    b, j, l = design(case)
    d = 0.35 * U.T + p * V.T + F.T * np.sqrt(b)
    h = np.linalg.cholesky(np.eye(j.shape[1]) - j.T @ j)
    t = (l - A @ j) @ np.linalg.inv(h.T)
    sig = np.linalg.cholesky(np.eye(6) - A @ A.T - d @ d.T - 0.0475 * V.T @ V - t @ t.T)
    return d, j, l, h, t, sig


def solution(need):
    # Minimum norm at given rate equals ||positive_part(need+rate)||.
    r = brentq(
        lambda z: np.linalg.norm((need + z).clip(0)) - np.sqrt(0.02),
        -max(need) - 1,
        -max(need) + 1,
    )
    return (need + r).clip(0), r


def objective(w, d, k):
    return (
        4
        - ((w @ A @ w.T) ** 2).sum()
        - ((w @ d) ** 2).sum()
        - beta * np.trace(w @ (A - k) @ w.T)
        + 0.04
    )


def transverse(t, rf, rv, x):
    a = np.cos(t) * U + np.sin(t) * F
    g = np.cos(t) * F - np.sin(t) * U
    w = np.sqrt(1 - x) * g + np.sqrt(x) * V
    n = -np.sqrt(x) * g + np.sqrt(1 - x) * V
    d = 0.35 * U.T + p * V.T + np.sqrt(0.402) * F.T
    k = rf * F.T @ F + rv * V.T @ V

    def fun(z):
        u = w + z.reshape(2, 2) @ n
        return objective(
            np.r_[a, np.linalg.solve(np.linalg.cholesky(u @ u.T), u)], d, k
        )

    step = 2e-4
    gr = np.array([(fun(v) - fun(-v)) / (2 * step) for v in np.eye(4) * step])
    h = np.array(
        [
            [
                (fun(u + v) - fun(u - v) - fun(-u + v) + fun(-u - v)) / (4 * step**2)
                for u in np.eye(4) * step
            ]
            for v in np.eye(4) * step
        ]
    )
    ev, z = np.linalg.eigh(h)
    return (
        np.linalg.norm(gr),
        ev[0],
        ev[-1],
        min(fun(sign * 0.002 * z[:, 0]) - fun(np.zeros(4)) for sign in [-1, 1]),
    )


def main():
    records = []
    cert = []
    E.mkdir(parents=True, exist_ok=True)
    m, r = solution(target)
    assert r > 0 and np.all(m < 1)
    d, j, l, h, t, s = law("asym")
    for name, q in [
        ("H1", np.zeros(2)),
        ("spectral", np.ones(2) * 0.1),
        ("CPA", m),
        ("reverse", m[::-1]),
    ]:
        k = l @ np.diag(q) @ j.T
        x = np.linspace(0.0001, cut, 5001)
        for i in range(2):
            b = asym[i]
            descent = (
                0.18 * x
                + p * np.sqrt(b) * (1 - 2 * x) / np.sqrt(x * (1 - x))
                - (b - p * p - 0.30 - beta * (0.3 + gain * q[i]))
            )
            exact = beta * gain * q[i] - margin(b)
            assert abs(exact - min(descent)) < 1.0e-7
            cert.append(
                dict(
                    method=name,
                    axis=i,
                    b=b,
                    allocation=q[i],
                    rate=exact,
                    grid=min(descent),
                    min_eig=np.linalg.eigvalsh(s @ s.T).min(),
                )
            )
    pd.DataFrame(cert).to_csv(E / "certificate.csv", index=False)
    for angle in np.linspace(-2, 2, 81):
        t = np.deg2rad(angle)
        for name, rf, rv in [("H1", 0, 0), ("CPA", 0.2, 0), ("uniform", 0.2, 0.2)]:
            a = np.sqrt(0.402) * np.cos(t) - 0.35 * np.sin(t)
            c = p * a
            d = a * a - p * p - 0.30 - beta * (0.3 + rf * np.cos(t) ** 2 - rv)
            z = (1 - np.sqrt(1 - 4 * (c / 0.36) ** (2 / 3))) / 2
            f = lambda x: d - 0.18 * x - c * (1 - 2 * x) / np.sqrt(x * (1 - x))
            pts = [1.0e-9, z, 1 - z, 1 - 1.0e-9]
            for i, (lo, hi) in enumerate(zip(pts, pts[1:])):
                if f(lo) * f(hi) < 0:
                    x = brentq(f, lo, hi)
                    records.append(
                        [
                            angle,
                            name,
                            margin(0.402, rf, rv, t),
                            i,
                            x,
                            *transverse(t, rf, rv, x),
                        ]
                    )
    pd.DataFrame(
        records,
        columns="angle method margin root fraction grad minimum maximum perturb".split(),
    ).to_csv(E / "transverse.csv", index=False)


if __name__ == "__main__":
    main()
