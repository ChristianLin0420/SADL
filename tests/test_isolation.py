import numpy as np
import torch
import pytest
from mh_peira_svreg.isolation import augmented, estimate, overlap, sym
from mh_peira_svreg.displacement import Heads, losses, expected, components
from mh_peira_svreg.selective import direct, auxiliary
from experiments.isolation.evaluate import top
from experiments.isolation.theory import check


def test_population_and_crossfit():
    # Gauss-Hermite integrates every polynomial here exactly.
    nodes, weights = np.polynomial.hermite_e.hermegauss(4)
    A = np.array([[1.0, 2.0], [-2.0, 3.0], [0.0, 0.0]])
    B = np.array([[0.0, 0.0], [0.1, 0.2], [2.0, 0.3]])
    err1 = A * 0.05
    err2 = B * 0.2
    p = 0.05
    out = np.zeros((3, 3))
    for c, pc in [(0, 1 - p), (1, p)]:
        for i, x in enumerate(nodes):
            for j, y in enumerate(nodes):
                a = np.array([x, y])
                v = c * np.arange(3) + 2 + (A + c * B) @ a
                u, t = [v - (A + p * B + e) @ a for e in (err1, err2)]
                out += (
                    pc
                    * weights[i]
                    * weights[j]
                    / (2 * np.pi)
                    * (a @ a - 2)
                    / 2
                    * sym(np.outer(u, t))
                )
    np.testing.assert_allclose(
        out, p * (1 - p) * B @ B.T + sym(err1 @ err2.T), atol=1e-12
    )


def test_constant_and_rotation():
    rng = np.random.default_rng(123)
    a = rng.normal(size=(120, 12, 2))
    v = np.cumsum(
        np.concatenate([np.zeros((120, 1, 4)), a @ rng.normal(size=(2, 4))], 1), 1
    )
    np.testing.assert_allclose(estimate(v, a, np.eye(4)), 0, atol=1e-20)
    v += rng.normal(size=v.shape)
    q = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    np.testing.assert_allclose(
        estimate(v, a, q), q.T @ estimate(v, a, np.eye(4)) @ q, atol=1e-12
    )
    with pytest.raises(ValueError):
        estimate(v[:3], a[:3], q)


def test_curvature():
    d = check()
    k = d[d.actuator == 0.2].set_index("model").K
    assert k.Cplus < 0 < k.CPA and k.Hplus > 0
    assert (d.K - d.finite).abs().max() < 1e-7


def test_direct_current_auxiliary_and_mixed_gradient():
    torch.manual_seed(1)
    w = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
    q = torch.linalg.qr(torch.randn(5, 2, dtype=torch.double)).Q
    x = torch.randn(5, 5, dtype=torch.double)
    N = x @ x.T
    F = augmented(x + x.T, N, q)
    assert torch.autograd.gradcheck(lambda v: direct(v, F, N), (w,))
    assert torch.autograd.gradgradcheck(lambda v: direct(v, F, N), (w,))
    a = torch.autograd.grad(direct(w, F, N), w)[0]
    b = torch.autograd.grad(auxiliary(w, F, N, F, N), w)[0]
    torch.testing.assert_close(a, b)
    t = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
    s = torch.stack([t.cos(), t.sin()])[None]
    I = torch.eye(2, dtype=torch.double)
    U = torch.ones((2, 1), dtype=torch.double) / 2**0.5
    assert (
        abs(torch.autograd.grad(direct(s, augmented(I, 2 * I, U), 2 * I), t)[0]) > 0.01
    )


def test_heads_and_replay():
    torch.manual_seed(17)
    h = Heads(3, 2, 67)
    x = torch.randn(2, 100, 13)
    y = torch.randn(2, 100, 2)
    a = h(x)
    loss = losses(a, y)
    loss.mean().backward()
    assert all(p.grad.isfinite().all() for p in h.parameters())
    z = torch.randn(16, 2)
    eps = torch.cat((z, -z))
    u = expected(a, y, eps)
    perm = torch.randperm(100)
    torch.testing.assert_close(expected(h(x[:, perm]), y[:, perm], eps), u[:, :, perm])
    a = torch.zeros_like(a)
    scores = expected(a, y, eps)
    torch.testing.assert_close(scores[1], scores[2])
    torch.testing.assert_close(scores[0], y.norm(dim=-1))


def test_short():
    raw = np.arange(32).reshape(2, 2, 8)
    np.testing.assert_equal(top(-raw, raw), np.full((2, 2), 3))
    np.testing.assert_equal(top(-raw, raw, 1), raw.argmin(-1))
