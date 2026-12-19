import numpy as np
import pytest
import torch
from mh_peira_svreg.theory import energy, moments, operator
from experiments.theory.dynamics import profile
from experiments.theory.pop import objective, threshold, d, h
from experiments.theory.sample import bayes, law


def test_covariance():
    rng = np.random.default_rng(1)
    x, y, a = [rng.normal(size=(100, k)) for k in (6, 4, 2)]
    t, f = moments(x, y, a)
    np.testing.assert_allclose(
        t[3, 1, 4], np.cov(x[:, 1] * x[:, 4], y[:, 1] * a[:, 1])[0, 1]
    )
    np.testing.assert_allclose(t, moments(-x, y, a)[0])
    np.testing.assert_allclose(f, -moments(-x, y, a)[1])
    u = moments(x, y, a[::-1])[0]
    np.testing.assert_allclose(operator(t, u), operator(u, t))
    with pytest.raises(ValueError):
        moments(x[:1], y[:1], a[:1])


def test_projector():
    rng = np.random.default_rng(55)
    w = torch.tensor(rng.normal(size=(4, 6)), requires_grad=True)
    H = torch.tensor(rng.normal(size=(6, 6)))
    assert torch.autograd.gradcheck(energy, (w, H))
    torch.testing.assert_close(
        energy(w, H), energy(torch.tensor(rng.normal(size=(4, 4))) @ w, H)
    )
    with pytest.raises(RuntimeError):
        energy(w * 0, H)


@pytest.mark.parametrize("r", [0, 0.5, 1, 1.5, 2])
def test_threshold(r):
    t = torch.tensor([0.3, 0.6], dtype=torch.double)
    assert abs(profile(t, r).item() - objective(t.tolist(), r * threshold)) < 1e-12
    g = torch.autograd.functional.hessian(lambda x: profile(x, r), 0 * t)
    np.testing.assert_allclose(
        g.numpy(), np.eye(2) * (2 * d - r * threshold * h), atol=1e-12
    )
    v = torch.autograd.functional.jacobian(lambda x: profile(x, r, shared=True), 0 * t)
    np.testing.assert_allclose(v.numpy(), -2 * 0.05 * np.sqrt(0.35))


def test_noise_bayes():
    for p in (0.01, 0.05, 0.2):
        assert np.linalg.det(law(p)) > 0
    assert abs(bayes(0.05) - 0.0375) < 1e-10


@pytest.mark.parametrize("block,removed", [(4, 0.45), (2, 0.72)])
def test_conditional_shift(block, removed):
    from experiments.theory.pop import A
    from mh_peira_svreg.mh_peira import energy_from_moments

    a = torch.tensor(A)
    corr = torch.zeros_like(a)
    corr[block : block + 2, block : block + 2] = torch.eye(2, dtype=a.dtype) * removed

    def loss(t):
        u, v, f = torch.split(torch.eye(6, dtype=a.dtype), 2)
        w = torch.cat((u, t.cos()[:, None] * f + t.sin()[:, None] * v))
        e = lambda b: energy_from_moments(2 * w @ b @ w.T, 2 * w @ w.T, 0.1)["energy"]
        return profile(t, 0.5) + 0.1 * (e(a - corr) - e(a))

    t = torch.zeros(2, dtype=a.dtype)
    curv = torch.autograd.functional.hessian(loss, t).numpy()
    np.testing.assert_allclose(
        curv,
        np.eye(2) * (d + (0.2 / 2.1) * removed * (1 if block == 2 else -1)),
        atol=1e-12,
    )
