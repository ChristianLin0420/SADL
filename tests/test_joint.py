import numpy as np, torch
from mh_peira_svreg.joint import protect, white, history, residuals, level, guarded_step
from mh_peira_svreg.allocation import CrossFit
from mh_peira_svreg.selective import direct, auxiliary
from experiments.joint.forecast import CostHeads
from torch import nn


def test_maximal_and_invariant():
    rng = np.random.default_rng(901)
    c = rng.normal(size=(20, 6))
    c[:, 5] = c[:, 1]
    p = protect(c)
    np.testing.assert_allclose(p @ p, p, atol=1e-13)
    np.testing.assert_allclose(p @ c, 0, atol=1e-13)
    assert np.linalg.matrix_rank(p, tol=1e-10) == 15
    r = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    transform = np.zeros((6, 6))
    transform[:2, :2] = r
    transform[2:, 2:] = np.kron(r, np.eye(2))
    np.testing.assert_allclose(p, protect(c @ transform), atol=1e-13)


def test_cross_moment_and_extremes():
    r = np.random.default_rng(902)
    x = r.normal(size=(24, 25, 32))
    a = r.normal(size=(24, 24, 2))
    h, l, u = history(x, a)
    a[:, 10] += 10 * r.normal(size=(24, 2))
    # Centering mixes samples, so compare pair differences at the first index.
    m = history(x, a)[0]
    np.testing.assert_allclose(m[::14] - m[0], h[::14] - h[0], atol=1e-13)
    h = h @ white(h)
    y = r.normal(size=(len(h), 6))
    p = protect(h.T @ y)
    v, w = residuals(h, l, u, p)
    np.testing.assert_allclose((l - v).T @ y, 0, atol=1e-12)
    np.testing.assert_allclose((u - w).T @ y, 0, atol=1e-12)
    np.testing.assert_allclose(residuals(h, l, u, 0 * p)[0], l)
    np.testing.assert_allclose(
        residuals(h, l, u, np.eye(20))[0], l - h @ (h.T @ l) / len(l), atol=1e-12
    )


def test_state_and_direct_gradients():
    torch.manual_seed(118)
    rand = lambda *k: torch.randn(*k, dtype=torch.double)
    x, y = rand(48, 8), rand(48, 8)
    F = x.T @ y + y.T @ x
    N = x.T @ x + y.T @ y
    w = rand(3, 8).requires_grad_()
    u, v = [
        torch.autograd.grad(loss, w)[0]
        for loss in (direct(w, F, N), auxiliary(w, F, N, F, N))
    ]
    torch.testing.assert_close(u, v)
    A, B = [(rand(80, 8), rand(80, 2)) for j in range(2)]
    assert torch.autograd.gradcheck(lambda w: level(w, A, B), w)
    r = torch.linalg.qr(rand(2, 2))[0]
    torch.testing.assert_close(
        level(w, A, B), level(w, (A[0], A[1] @ r), (B[0], B[1] @ r))
    )


def test_maxmin_and_no_commit():
    torch.manual_seed(176)
    w = torch.randn(3, 6, dtype=torch.double)
    guard = CrossFit(torch.randn(1, 32, 4, 6, dtype=torch.double), w.T[None], 0.015)
    g = torch.randn_like(w)
    snapshot = w.clone()
    d, valid, t, _ = guarded_step(
        w, guard, [g, g], g, torch.ones_like(w), torch.zeros_like(w), 0.003
    )
    assert (
        valid
        and t > 0
        and (d * g).sum() < 0
        and guard.errors((w + d).T[None]).max() < 0.015
    )
    d, valid, t, _ = guarded_step(
        w, guard, [g, -g], g, torch.ones_like(w), torch.zeros_like(w), 0.003
    )
    assert valid and abs(t) < 1e-6
    torch.testing.assert_close(w, snapshot)


def test_aux_variable_length():
    head = CostHeads.__new__(CostHeads)
    nn.Module.__init__(head)
    for j, (a, b) in enumerate([(20, 64), (64, 64), (64, 4)]):
        setattr(head, "W" + str(j), torch.randn(8, a, b))
        setattr(head, "b" + str(j), torch.zeros(8, 1, b))
    assert head(torch.zeros(8, 13, 2, 20)).shape == (8, 13, 2, 4)


def test_bound_on_finite_bank():
    rng = np.random.default_rng(667)
    c = rng.normal(size=(96, 32))
    proxy = c + rng.normal(size=c.shape)
    reg = c[np.arange(96), proxy.argmin(1)] - c.min(1)
    assert (reg <= 2 * np.abs(proxy - c).max(1)).all()
