import numpy as np
import torch
import pytest
from experiments.adaptive.mechanism import (
    A,
    F,
    J,
    L,
    U,
    V,
    asym,
    law,
    solution,
    margin,
    beta,
    gain,
    target,
)
from experiments.adaptive.path import path, solve
from experiments.adaptive.identify import contrast
from mh_peira_svreg.adaptive import polar, fit_switch, branches, score, features


def test_covariance_and_separation():
    d, j, l, h, t, r = law("asym")
    assert np.allclose(j.T @ j + h @ h.T, np.eye(2))
    assert np.allclose(A @ j + t @ h.T, l)
    assert np.allclose(
        A @ A + d @ d.T + 0.0475 * V.T @ V + t @ t.T + r @ r.T, np.eye(6)
    )
    m, rho = solution(target)
    assert rho > 0 and np.isclose(m @ m, 0.02)
    assert np.all(beta * gain * m > margin(asym))
    assert (beta * gain * 0.1 - margin(asym)).min() < 0
    z, w = path(U.T, F.T, V.T, A, d, J, L)
    ans, ok = solve(z, J, L, V.T)
    assert ok and np.max(abs(ans - np.diag(m))) < 0.0001
    assert np.allclose(w.T @ w, np.eye(4))


def test_gain_rank():
    t = np.arange(9).reshape(3, 3)
    a = np.array([1, -1, 1, -1])
    b = np.array([-1, -1, 1, 1])
    y = 7 + a[:, None, None] * t + b[:, None, None] * np.eye(3)
    assert np.allclose(contrast(y, a, b), t)
    assert contrast(y, a, a) is None


def test_angles():
    assert margin(0.402, 0.2, 0, -np.pi / 180) > 0
    assert margin(0.402, 0.2, 0, np.pi / 180) < 0
    assert margin(0.402) > 0 > margin(0.402, 0.2)


def test_projection():
    rng = np.random.default_rng(1)
    d = rng.normal(size=(6, 2))
    w = polar(rng.normal(size=(6, 4)))
    P = w @ w.T
    assert np.isclose(
        np.linalg.norm(d - w @ np.linalg.lstsq(w, d, rcond=None)[0]),
        np.linalg.norm((np.eye(6) - P) @ d),
    )
    with pytest.raises(ValueError):
        polar(np.zeros((3, 2)))


def test_branches():
    rng = np.random.default_rng(31)
    a = rng.normal(size=(16, 32, 2))
    x = rng.normal(size=(16, 33, 4))
    par = fit_switch(x, a, np.eye(4))
    u = a[:2, :6].reshape(2, 2, 3, 2)
    z, p = branches(par, x[:2, 0], u)
    assert z.shape == (2, 2, 8, 4) and np.allclose(p.sum(-1), 1)
    costs = score(par, x[:2, 0], np.zeros((2, 2, 4)), z, p)
    assert np.isfinite(costs).all() and (costs >= 0).all()


def test_integrated_gap():
    p = np.array([0.1, 0.3, 0.6, 0.8])
    t = np.linspace(0, 1, 10001)
    q = p.reshape(-1, 2).mean(1)
    gap = np.maximum(p[:, None] - t, 0).mean(0) - np.maximum(q[:, None] - t, 0).mean(0)
    assert np.isclose(np.trapezoid(gap, t), 0.5 * (p.var() - q.var()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU 0 test")
def test_disk():
    from experiments.adaptive.posterior import disk

    mu = torch.zeros((1, 10, 2), dtype=torch.double, device="cuda")
    p = disk(mu, torch.ones_like(mu[:, 0]), 64)
    assert (p - 0.05).abs().max() < 1.0e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU 0 test")
def test_physical_gpu_zero():
    from experiments.preservation.bank import receipt

    assert receipt()["physical_gpu"] == 0
