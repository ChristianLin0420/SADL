from copy import deepcopy
import pytest
import torch
from mh_peira_svreg.preservation import Preservation, select_anchor
from mh_peira_svreg.feature_preservation import feature_error
from experiments.conditional.phase import coefficient


def sample():
    g = torch.Generator().manual_seed(777)

    def draw(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.double)

    return draw(2, 8, 9, 7), draw(2, 7, 3), draw(2, 7, 3).requires_grad_()


def test_crossfit_gradient_and_unseen_fold():
    x, t, w = sample()
    p = Preservation(x, t, 0.03)
    z = x @ w[:, None]
    u = (x @ t[:, None]).requires_grad_()
    e = feature_error(z, u, range(4), range(4, 8))
    loss, value = p(w)
    torch.testing.assert_close(value, e)
    torch.testing.assert_close(p(w, x[:, 4:].flatten(1, 2))[1], e)
    torch.testing.assert_close(p(w, x[:, 4:])[1], e)
    g = torch.autograd.grad(loss.sum(), w)[0]
    ge, gu = torch.autograd.grad(
        (0.5 * (e - 0.03).relu().square()).sum(), (w, u), allow_unused=True
    )
    torch.testing.assert_close(g, ge)
    assert gu is None
    assert torch.autograd.gradcheck(lambda a: p(a)[0], (w,), fast_mode=True)


def test_dual_and_resume():
    x, t, w = sample()
    p = Preservation(x, t, 0.03)
    p.update(p(w)[1])
    assert (p.dual > 0).all() and not p.dual.requires_grad
    clone = Preservation(x, t, 0.1)
    clone.load_state_dict(deepcopy(p.state_dict()))
    p.eval().update(torch.ones(2))
    torch.testing.assert_close(p.dual, clone.dual)
    p.train()
    torch.testing.assert_close(p(w), clone(w))
    for v in (p, clone):
        v.update(v(w)[1])
    torch.testing.assert_close(p.state_dict(), clone.state_dict())
    p.update(torch.full((2,), 1e4))
    assert (p.dual == 0.5).all()


def test_controlled_replicas_and_null():
    x, _, _ = sample()
    anchor = select_anchor(x[..., :3], x, [1, 2])
    assert anchor.mask.all()
    zero = select_anchor(x[..., :3], x * 0, [1, 2])
    assert not zero.mask.any()
    with pytest.raises(ValueError):
        select_anchor(x, x[:, :6], [1, 2])
    with pytest.raises(ValueError):
        feature_error(x, x, range(4), range(3, 7))
    with pytest.raises(ValueError):
        Preservation(x, x[:, 0, 0].unsqueeze(-1), -0.1)


def test_degenerate_and_autocast():
    x, t, w = sample()
    for target in (t, t * 0):
        p = Preservation(x.float(), target.float(), 0.1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, val = p(w.float() * 0)
        assert (
            torch.isfinite(val).all()
            and torch.isfinite(torch.autograd.grad(loss.sum(), w)[0]).all()
        )


def test_scalar_transition():
    for h in (0, 10):
        s, k, *_ = coefficient(0.95, 0.4, h, 0.2, "CPA")
        d = k / (2 * s * s)
        for eps in (0.01, 0.03, 0.07):
            v = torch.linspace(0, eps, 101, dtype=torch.double)
            f = s * s * (d * v - 0.05**2 * v * v)
            assert int(f.argmin()) == (100 if h else 0)
