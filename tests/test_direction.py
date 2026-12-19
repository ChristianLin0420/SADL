import numpy as np
import torch
import pytest
from copy import deepcopy
from mh_peira_svreg.direction import (
    residual,
    retract,
    MatrixH1,
    contrast,
    robust,
    safe,
    proposals,
)
from mh_peira_svreg.residual_peira import conditional_moments
from mh_peira_svreg.residual_projection import full_rank_basis
from experiments.direction.math_checks import chart, points


def tensors():
    g = torch.Generator().manual_seed(31)
    return [
        torch.randn(*v, generator=g, dtype=torch.double)
        for v in [(3, 8, 7, 4), (3, 8, 6, 5)]
    ]


@pytest.mark.parametrize("alpha", [0, 0.19, 1])
def test_scalar(alpha):
    z, h = tensors()
    a, b, _ = conditional_moments(z, h, full_rank=True, fraction=alpha)
    q = full_rank_basis(h)[0]
    e, f = residual(z, q, torch.eye(5, dtype=z.dtype) * alpha)
    torch.testing.assert_close(a, e)
    torch.testing.assert_close(b, f)


def test_rotation():
    z, h = tensors()
    q = full_rank_basis(h)[0]
    rot = torch.linalg.qr(h[0, 0, :5])[0]
    mat = torch.diag(torch.arange(5, dtype=torch.double) / 5)
    s = residual(z, q, mat)[0]
    torch.testing.assert_close(s, residual(z, q @ rot, rot.T @ mat @ rot)[0])
    j, l = z[0, 0, :5].T.numpy(), z[0, 1, :5].T.numpy()
    f = np.diag([1, 1, 0, 0])
    v = np.eye(4) - f
    r = rot.numpy()
    np.testing.assert_allclose(
        contrast(j @ r, l @ r, f, v), r.T @ contrast(j, l, f, v) @ r
    )


def test_resume():
    z, h = tensors()
    obj = MatrixH1(4, torch.eye(5, dtype=z.dtype).repeat(3, 1, 1), 100).double()
    obj(z, h)
    model = deepcopy(obj)
    model.mask.zero_()
    model.load_state_dict(deepcopy(obj.state_dict()))
    torch.testing.assert_close(model(z + 0.2, h), obj(z + 0.2, h))
    assert model.step == obj.step


@pytest.mark.parametrize("k", [3, 4, 6])
def test_preserve(k):
    a = torch.eye(9, dtype=torch.double)[:2]
    w = torch.randn(k, 9, dtype=torch.double)
    v = retract(w, a)
    torch.testing.assert_close(v[:2], a)
    torch.testing.assert_close(v @ v.T, torch.eye(k, dtype=w.dtype))
    with pytest.raises(ArithmeticError):
        retract(torch.zeros_like(w), a)


def test_null_reversal():
    g = np.diag([0.1, 0.1, -0.1, -0.1])
    np.testing.assert_allclose(robust(g, 0.02), np.diag([1, 1, 0, 0]), atol=1e-8)
    np.testing.assert_allclose(robust(g, 0.02) + robust(-g, 0.02), np.eye(4), atol=1e-8)
    assert not robust(g, 0.2).any()
    kw = dict(gap=0.1, error=0.04, lower=0.12, required=0.08, anchored=True)
    assert safe(g, **kw).any()
    for key, val in [("anchored", False), ("gap", 0), ("error", 0.05), ("lower", 0.07)]:
        assert not safe(g, **(kw | {key: val})).any()


def test_hessian():
    roots = points(0.402, 0, 1)
    assert len(roots) == 3
    for i, x in enumerate(roots):
        assert (chart(0.402, x, 0, 0, 1)[2] > 0) == (i != 1)
    assert len(points(0.402, 0.2, 1)) == 1


def test_oblique_anchor_repeated():
    gen = torch.Generator().manual_seed(128)
    a = torch.linalg.qr(torch.randn(6, 2, generator=gen, dtype=torch.double))[0].T
    w = torch.randn(4, 6, generator=gen, dtype=torch.double)
    for _ in range(100):
        w = retract(w + 0.1 * torch.randn(4, 6, generator=gen, dtype=torch.double), a)
        torch.testing.assert_close(
            w @ w.T, torch.eye(4, dtype=w.dtype), atol=1e-12, rtol=0
        )
        torch.testing.assert_close(w[:2], a)


def test_adam_resume():
    import copy

    z, h = tensors()
    peira = MatrixH1(4, torch.eye(5, dtype=z.dtype).repeat(3, 1, 1), 100).double()
    w = torch.nn.Parameter(torch.eye(4, dtype=z.dtype))
    opt = torch.optim.Adam([w], lr=0.01)

    def step():
        opt.zero_grad()
        loss = peira(z @ w.T, h).sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            w.copy_(retract(w, torch.eye(4, dtype=w.dtype)[:2]))
        return w.detach().clone(), peira.sigma.clone(), loss.detach()

    step()
    state = copy.deepcopy((opt.state_dict(), peira.state_dict(), w.detach()))
    ref = step()
    opt.load_state_dict(state[0])
    peira.load_state_dict(state[1])
    with torch.no_grad():
        w.copy_(state[2])
    torch.testing.assert_close(step(), ref, atol=0, rtol=0)
