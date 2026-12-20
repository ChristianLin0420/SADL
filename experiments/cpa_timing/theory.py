"""Numerical tests of the profiled objective, order and timing boundary."""

import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.special import expit
import torch


def run():
    f, o, c, a = 0.8, 0.5, 0.1, 0.42
    z = torch.linspace(0, np.pi / 2, 201, dtype=torch.double, requires_grad=True)
    x = z.sin() ** 2
    d = f - o
    rho = f - d * x
    err = []
    for rf, ro in [(0.3, 0), (0, 0.2), (0, 0)]:
        U = 4 * c * (rf - ro)
        cross = rho - rf * (1 - x) - ro * x
        # Optimize slope and action coefficient analytically, envelope derivative.
        w = rho.detach()
        v = (np.sqrt(a) * z.sin()).detach()
        loss = (
            1 + w * w + v * v - 2 * w * rho - 2 * v * np.sqrt(a) * z.sin() - c * cross
        )
        g = torch.autograd.grad(loss.sum(), z, retain_graph=True)[0]
        pred = 4 * (a - d * (2 * f + c) + 2 * d * d * x) + U
        err.append(
            float(
                torch.max(abs(-g * 2 * z.sin() * z.cos() - x * (1 - x) * pred)).detach()
            )
        )
    assert max(err) < 1e-12
    assert x[0] == 0 and g[0] == 0
    result = {}
    for k in [0.36, 0, -0.36]:
        pairs = []
        for drive in [(0.12, 0), (0, 0.12), (0, 0)]:
            q = -0.35
            for dur, u in zip([6, 6, 4], (*drive, 0)):
                q = solve_ivp(
                    lambda _, s: k * np.tanh(s / 2) + u,
                    (0, dur),
                    [q],
                    rtol=1e-11,
                    atol=1e-12,
                ).y[0, -1]
            pairs.append(float(expit(q)))
        result[str(k)] = pairs
        assert (
            np.sign(k) == np.sign(pairs[0] - pairs[1])
            if k
            else abs(pairs[0] - pairs[1]) < 1e-10
        )
    tau = quad(lambda q: 1 / (0.36 * np.tanh(q / 2) + 0.12), -0.35, 0)[0]
    qend = solve_ivp(
        lambda _, s: 0.36 * np.tanh(s / 2) + 0.12,
        (0, tau),
        [-0.35],
        rtol=1e-11,
        atol=1e-12,
    ).y[0, -1]
    assert abs(qend) < 1e-9 and 0.36 * np.tanh(-0.35 / 2) + 4 * 0.003 / 2.1 * 0.3 < 0
    rng = np.random.default_rng(7012)
    for i in range(500):
        b = rng.uniform(0.01, 0.2)
        k = rng.choice([-1, 0, 1])
        early, late = rng.normal() * np.ones(2)
        sign = rng.choice([-1, 1])
        for t in range(40):
            early += k * b * np.tanh(early) + sign * 0.02 * (t < 10)
            late += k * b * np.tanh(late) + sign * 0.02 * (20 <= t < 30)
        assert (early - late) * k * sign > 0 if k else abs(early - late) < 1e-10
    O, F = rng.normal(size=(2, 200000))
    sign_errors = []
    for share in [0.1, 0.5, 0.9]:
        signal = np.sqrt(share) * O + np.sqrt(1 - share) * F
        e = float((O * signal < 0).mean())
        assert abs(e - np.arccos(np.sqrt(share)) / np.pi) < 0.005
        sign_errors.append(e)
    return dict(
        gradient_max=max(err),
        cases=result,
        tau=tau,
        discrete_checks=500,
        gaussian_sign_errors=sign_errors,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
