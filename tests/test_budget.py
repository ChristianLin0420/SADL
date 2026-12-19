import numpy as np, torch, pytest
from mh_peira_svreg.budget import (
    contraction,
    amplitude,
    profile_gain,
    gain,
    sample_weights,
    goal_losses,
)
from numpy.linalg import norm


def test_diagonal():
    eye = np.eye(2)
    m, gap, _ = contraction(eye, eye[:, :1], eye[:, 1:], (0.1, 0.4))
    assert np.allclose(m, np.diag([0.1, 0.4]), atol=1e-6) and gap < 1e-6
    with pytest.raises(ValueError):
        contraction(eye, eye, eye, (-1, 0))


@pytest.mark.parametrize("caps", [(0, 0), (0.1, 0.1), (0, 0.2), (0.1, 1), (1, 1)])
def test_budget(caps):
    rng = np.random.default_rng(34)
    b, c, d = [rng.normal(size=(10, k)) for k in [2, 2, 4]]
    m, g, floor = contraction(b, c, d, caps)
    w = np.linalg.eigvalsh(m)
    assert w.min() >= -1e-8 and w.max() <= 1 + 1e-8
    assert np.allclose(m, m.T)
    for x, cap in zip([c, d], caps):
        assert norm(m @ x) <= cap * norm(x) + 1e-7
    loss = norm(b - m @ b) ** 2 / norm(b) ** 2
    assert abs(loss - floor - g) < 1e-8 and -1e-7 < g < 1e-4
    assert loss <= (1 - min(caps)) ** 2 + 1e-5
    assert 1 - loss <= amplitude(b, c, d, caps) + 1e-6


def test_gain_and_null():
    rng = np.random.default_rng(42)
    x, a = [rng.normal(size=(4000, 2)) for _ in range(2)]
    r = x[:, :1] * a
    pred = gain(x, a, r, x)
    np.testing.assert_allclose(pred[:, 0], x[:, 0], atol=0.025)
    assert norm(gain(x, a * 0, r, x)) == 0
    assert np.mean(gain(x, np.roll(a, 14, 0), r, x) ** 2) < 0.02


def test_profile_and_gradient():
    torch.manual_seed(7)
    sample = tuple(torch.randn(128, 2, dtype=torch.double) for j in range(3))
    w = torch.eye(2, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: profile_gain(v, sample, sample), w)


def test_goal():
    torch.manual_seed(9)
    y, s, d = torch.randn(3, 20, 2, dtype=torch.double)
    g = torch.stack([s + d, s - d], 1)
    draws = torch.randn(3, 20, 8, 2, dtype=torch.double, requires_grad=True)
    a, b, p, t = goal_losses(draws, y, g)
    aa, bb, q, u = goal_losses(draws, y, g.flip(1))
    assert torch.allclose(p, q.flip(-1)) and torch.allclose(b, bb)
    assert torch.allclose(t[:, 1] ** 2 - t[:, 0] ** 2, 4 * ((y - s) * d).sum(1))
    assert ((p[..., 1] - p[..., 0]).abs() <= 2 * d.norm(dim=-1) + 1e-9).all()
    assert torch.isfinite(torch.autograd.grad(b.mean(), draws)[0]).all()


def test_sampling():
    p, w = sample_weights(np.arange(100.0))
    assert np.min(p) > 0 and np.allclose(p * w, 0.01)


def test_minimax():
    b = np.random.default_rng(0).normal(size=(5, 2))
    m = 0.1 * np.eye(5)
    assert np.isclose(1 - (norm(b - m @ b) / norm(b)) ** 2, 0.19)
