import copy
import pytest
import torch
from mh_peira_svreg import MHPEIRALoss, direct_mh_peira_energy
from mh_peira_svreg.residual_projection import action_history
from mh_peira_svreg.residual_peira import (
    ResidualH1,
    direct_residual_energy,
    conditional_moments,
)


def test_history():
    a = torch.arange(16.0).reshape(2, 8, 1)
    w = action_history(a, 3)
    assert w.shape == (2, 5, 3)
    for t in range(5):
        torch.testing.assert_close(w[:, t], a[:, t : t + 3, 0])
    a[:, -1] = -50
    assert w.max() == 14
    with pytest.raises(ValueError):
        action_history(a, 8)


def test_dense_reference_rank_gradient_and_resume():
    torch.manual_seed(101)
    z = torch.randn(2, 5, 7, 3, dtype=torch.double, requires_grad=True)
    w = torch.randn(2, 5, 6, 2, dtype=torch.double)
    w[0, :, :, 1] = w[0, :, :, 0]
    s, n, _ = conditional_moments(z, w)
    for i in range(2):
        v = w[i].reshape(-1, 2)
        x, y = z[i, :, :-1].reshape(-1, 3), z[i, :, 1:].reshape(-1, 3)
        r = torch.eye(len(v)) - v @ torch.linalg.pinv(v)
        torch.testing.assert_close(s[i], (x.T @ r @ y + y.T @ r @ x) / len(v))
        torch.testing.assert_close(n[i], (x.T @ x + y.T @ y) / len(v))
    obj = ResidualH1(3, replicas=2).double()
    first = obj(z, w)
    assert first["rank"].tolist() == [1, 2]
    exact = direct_residual_energy(z, w)
    torch.testing.assert_close(first["energy"], exact)
    g = torch.autograd.grad(first["loss"].sum(), z)[0]
    torch.testing.assert_close(g, torch.autograd.grad(exact.sum(), z)[0])
    assert g[:, :, 0].norm() > 0 and g[:, :, -1].norm() > 0
    saved = copy.deepcopy(obj.state_dict())
    obj.eval()(z * 2, w)
    assert all(
        torch.equal(v, saved[k]) and not v.requires_grad
        for k, v in obj.state_dict().items()
    )
    clone = ResidualH1(3, replicas=2).double()
    clone.load_state_dict(saved)
    torch.testing.assert_close(obj.train()(z * 2, w), clone(z * 2, w))
    torch.testing.assert_close(obj.state_dict(), clone.state_dict())


def test_h1_limit_and_hessian():
    z = torch.randn(4, 3, 2, dtype=torch.double, requires_grad=True)
    w = torch.zeros(4, 2, 1, dtype=torch.double)
    torch.testing.assert_close(
        direct_residual_energy(z, w), direct_mh_peira_energy(z, (1,))
    )
    torch.testing.assert_close(
        ResidualH1(2).double()(z, w)["loss"], MHPEIRALoss(2, (1,)).double()(z)["loss"]
    )
    w.normal_()
    assert torch.autograd.gradgradcheck(
        lambda x: direct_residual_energy(x, w), (z,), fast_mode=True
    )


def test_reject_bad_history():
    z = torch.randn(2, 3, 2)
    for w in [
        torch.zeros(2, 2, 4),
        torch.zeros(2, 1, 1),
        torch.full((2, 2, 1), float("nan")),
        torch.zeros(2, 2, 1, requires_grad=True),
    ]:
        with pytest.raises(ValueError):
            ResidualH1(2)(z, w)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_amp_and_collapse(device):
    z = torch.zeros(8, 5, 2, requires_grad=True, device=device)
    with torch.autocast(device, dtype=torch.bfloat16):
        loss = ResidualH1(2).to(device)(z, torch.ones(8, 4, 3, device=device))["loss"]
    assert (
        loss.dtype == torch.float32
        and torch.isfinite(torch.autograd.grad(loss, z)[0]).all()
    )


def test_full_rank_agrees():
    w = torch.randn(3, 16, 4, 6, dtype=torch.double)
    z = torch.randn(3, 16, 5, 3, dtype=torch.double, requires_grad=True)
    s = ResidualH1(3, replicas=3).double()(z, w)
    t = ResidualH1(3, replicas=3, full_rank=True).double()(z, w)
    torch.testing.assert_close(s, t)
    torch.testing.assert_close(
        torch.autograd.grad(s["loss"].sum(), z)[0],
        torch.autograd.grad(t["loss"].sum(), z)[0],
    )


def test_dose_limit_checkpoint():
    x = torch.randn(20, 7, 3)
    w = torch.randn(20, 6, 10)
    zero = ResidualH1(3, fraction=0)
    torch.testing.assert_close(
        zero(x, w)["loss"], MHPEIRALoss(3, horizons=(1,))(x)["loss"]
    )
    restored = ResidualH1(3)
    restored.load_state_dict(zero.state_dict())
    assert restored.fraction.item() == 0
    with pytest.raises(ValueError):
        ResidualH1(3, fraction=2)


def test_single_crossing_at_reoptimized_scale():
    from experiments.conditional.phase import coefficient

    # The theorem applies to D, not the magnitude of the angular curvature.
    for q in (0.9, 0.95, 0.999):
        for beta in (0.05, 0.2, 0.4):
            for alpha in (0.03, 0.1, 0.2, 0.3):
                rows = [coefficient(q, beta, h, alpha, "CPA") for h in range(21)]
                scales = [s for s, *_ in rows]
                d = [k / (2 * s**2) for s, k, *_ in rows]
                assert all(0 < s < 1 for s in scales)
                assert all(x > y for x, y in zip(scales, scales[1:]))
                assert all(x > y for x, y in zip(d, d[1:]))
                if (q, beta, alpha) == (0.95, 0.4, 0.2):
                    assert d[8] > 0 > d[9]
