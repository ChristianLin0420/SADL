import pytest
import torch
from mh_peira_svreg.allocation import Slots, CrossFit, CheckedAdam


def test_weighted_subspace():
    torch.manual_seed(11)
    x = torch.randn(3, 5, 17, 8, dtype=torch.double)
    h = torch.randn(3, 5, 16, 4, dtype=torch.double)
    t = torch.randn(3, 8, 3, dtype=torch.double)
    axes = torch.diag_embed(
        torch.tensor(
            [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.double
        )
    )
    s = Slots(x, h, t, axes)
    w = s.exact(torch.randn_like(t))
    torch.testing.assert_close(w @ axes, t @ axes)
    r = s.residual(w)
    torch.testing.assert_close(s.target.mT @ s.n @ r, torch.zeros_like(axes))
    d = s.diagnostics(w)
    assert (d["res_rank"] == torch.tensor([1, 3, 0])).all()
    assert (d["cpa_rho"] <= d["cpa_top"] + 1e-10).all()
    assert d["res_var"][2] < 1e-20
    assert (d["cpa_gap"] >= 0).all()


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Parameter(torch.randn(2, 3, 8))
        self.bias = torch.nn.Parameter(torch.randn(2, 3))


def test_rollback():
    torch.manual_seed(12)
    m = Model()
    opt = torch.optim.Adam(m.parameters(), lr=0.003)
    (m.encoder.sum() + m.bias.sum()).backward()
    opt.step()
    x = torch.randn(2, 16, 20, 8)
    guard = CrossFit(x, m.encoder.detach().mT, 0.01)
    c = CheckedAdam(m, opt, guard)
    c.lr = 10
    before = [v.clone() for v in [*m.parameters(), c.age, *sum(c.mom, ())]]
    ok = c.step(max_halves=0)
    assert not ok.any()
    for a, b in zip(before, [*m.parameters(), c.age, *sum(c.mom, ())]):
        assert torch.equal(a, b)
    c.lr = 0.003
    for _ in range(30):
        c.step()
        assert (guard.errors(m.encoder.mT) <= 0.01).all()
    assert c.age.min() > 1
    with pytest.raises(ValueError):
        CheckedAdam(m, opt, CrossFit(x, torch.randn(2, 8, 3), 0.01))


def test_adam_replica_commit():
    torch.manual_seed(123)
    m = Model()
    opt = torch.optim.Adam(m.parameters(), lr=0.003)
    (m.encoder.sum() + m.bias.sum()).backward()
    opt.step()
    x = torch.randn(2, 16, 20, 8)
    guard = CrossFit(x, m.encoder.detach().mT, 0.01)
    c = CheckedAdam(m, opt, guard)
    for p in m.parameters():
        p.grad[0].mul_(0.0)
    # Only first replica has a nonzero proposed displacement.
    for b, v in c.mom:
        b[1].zero_()
    for p in m.parameters():
        p.grad[1].zero_()
    c.lr = 10.0
    assert c.step(max_halves=0).tolist() == [False, True]
    assert c.age.tolist() == [1, 2]


def test_exact_bound_and_tie():
    x = torch.eye(4, dtype=torch.double)[None, None].repeat(1, 2, 1, 1)
    h = torch.randn(1, 2, 3, 1, dtype=torch.double)
    w = torch.eye(4, dtype=torch.double)[None, :, :2]
    s = Slots(x, h, w, torch.zeros(1, 2, 2, dtype=torch.double))
    L = torch.linalg.cholesky(s.n)
    op = torch.linalg.inv(L) @ s.sc @ torch.linalg.inv(L.mT)
    ev, V = torch.linalg.eigh(op)
    top = torch.linalg.solve(L.mT, V[:, :, -1:])
    assert torch.allclose(ev[:, -1], s.eig["cpa"][:, -1])
    torch.testing.assert_close((top.mT @ s.sc @ top).flatten(), ev[:, -1])
    # A repeated eigenvalue has multiple maximizers.
    for j in range(2):
        v = torch.linalg.inv(L.mT)[:, :, j : j + 1]
        torch.testing.assert_close(
            (v.mT @ s.n @ v).flatten(), torch.ones(1, dtype=x.dtype)
        )
