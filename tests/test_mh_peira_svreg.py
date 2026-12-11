"""Checks distinguish the exact energy, EMA approximation, and GPU identity."""
import copy
import importlib
import importlib.util
import os
import subprocess

import pytest
import torch


def api():
    assert importlib.util.find_spec("mh_peira_svreg") is not None, "research package is missing"
    return importlib.import_module("mh_peira_svreg")


def sample():
    return torch.randn(5, 17, 4, generator=torch.Generator().manual_seed(41), dtype=torch.float64)


def reference(z, horizons=(1, 2, 4, 8), reg=0.1):
    result = z.new_zeros(())
    for h in horizons:
        x, y = z[:, :-h].flatten(0, 1), z[:, h:].flatten(0, 1)
        s = (y.T @ x + x.T @ y) / len(x)
        n = (x.T @ x + y.T @ y) / len(x)
        q = torch.linalg.solve(n + reg * torch.eye(z.shape[-1], dtype=z.dtype, device=z.device), torch.eye(z.shape[-1], dtype=z.dtype, device=z.device))
        result = result + (-0.5 * torch.trace(s @ q) + reg * 0.5 * torch.trace(n)) / len(horizons)
    return result


def test_direct_energy_matches_independent_reference():
    m = api()
    z = sample().requires_grad_()
    expected = reference(z)
    actual = m.direct_mh_peira_energy(z)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0])


def test_aux_gradient_exactness():
    m = api()
    z = sample().requires_grad_()
    loss = m.MHPEIRALoss(4).double()
    aux = loss(z)["loss"]
    g1 = torch.autograd.grad(aux, z)[0]
    g2 = torch.autograd.grad(reference(z), z)[0]
    torch.testing.assert_close(g1, g2, atol=1e-4, rtol=1e-4)


def test_outer_autocast_does_not_change_exact_or_auxiliary_gradients():
    m = api()
    z = sample().float().requires_grad_()
    expected = torch.autograd.grad(reference(z), z)[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        direct = m.direct_mh_peira_energy(z)
        auxiliary = m.MHPEIRALoss(4)(z)["loss"]
    torch.testing.assert_close(torch.autograd.grad(direct, z)[0], expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(auxiliary, z)[0], expected, atol=1e-6, rtol=1e-5)


def test_replica_svreg_directions_are_independent_and_reproducible():
    m = api()
    z = sample().float()[None].repeat(2, 1, 1, 1)
    z[..., 0] *= 2
    regularizer = m.SVRegLoss(num_projections=8)
    a = regularizer(z, generator=torch.Generator().manual_seed(5))
    b = regularizer(z, generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(a, b)
    assert a[0] != a[1]


def test_independent_replicas_do_not_mix_moments_or_gradients():
    m = api()
    z = torch.stack([sample(), sample() * 2]).requires_grad_()
    ensemble = m.MHPEIRALoss(4, replicas=2).double()
    actual = ensemble(z)["loss"]
    expected = torch.stack([reference(z[i]) for i in range(2)])
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), z)[0], torch.autograd.grad(expected.sum(), z)[0])
    assert not torch.equal(ensemble.sigma[0, 0], ensemble.sigma[0, 1])


def test_both_temporal_views_receive_gradients():
    m = api()
    z = sample().requires_grad_()
    m.MHPEIRALoss(4).double()(z)["loss"].backward()
    assert z.grad[:, 0].norm() > 0
    assert z.grad[:, -1].norm() > 0


def test_no_backprop_through_inverse_or_ema_history():
    m = api()
    loss = m.MHPEIRALoss(4).double()
    for _ in range(3):
        loss(sample().requires_grad_())["loss"].backward()
    for _, b in loss.named_buffers():
        assert not b.requires_grad and b.grad_fn is None
    assert loss.step.item() == 3


def test_evaluation_freezes_state():
    m = api()
    loss = m.MHPEIRALoss(4).double()
    loss(sample())
    before = copy.deepcopy(loss.state_dict())
    loss.eval()(sample())
    assert all(torch.equal(before[k], v) for k, v in loss.state_dict().items())


def test_checkpoint_resume_reproduces_next_update():
    m = api()
    a = m.MHPEIRALoss(4, total_steps=12).double()
    a(sample())
    b = m.MHPEIRALoss(4, total_steps=12).double()
    b.load_state_dict(copy.deepcopy(a.state_dict()))
    out_a, out_b = a(sample() * 1.2), b(sample() * 1.2)
    torch.testing.assert_close(out_a["loss"], out_b["loss"])
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


@pytest.mark.parametrize("kwargs", [{"horizons": (0, 1)}, {"horizons": (1, 1)}, {"weights": (1.0,)}, {"weights": (1, 1, -1, 1)}, {"reg": 0.0}, {"reg": (0.1,)}, {"ema_lr": 1.1}, {"total_steps": 0}])
def test_invalid_configuration_rejected(kwargs):
    m = api()
    with pytest.raises(ValueError):
        m.MHPEIRALoss(4, **kwargs)


def test_short_windows_fail_without_mutating_state():
    m = api()
    loss = m.MHPEIRALoss(4)
    with pytest.raises(ValueError, match="horizon"):
        loss(torch.zeros(2, 8, 4))
    assert loss.step.item() == 0


def test_all_horizons_contribute():
    m = api()
    out = m.MHPEIRALoss(4).double()(sample())
    for h in (1, 2, 4, 8):
        assert f"energy_h{h}" in out and f"pairs_h{h}" in out
        assert out[f"pairs_h{h}"].item() == 5 * (17 - h)


@pytest.mark.parametrize("scale", [0.0, 1e-10, 1.0])
def test_collapsed_and_rank_deficient_inputs_are_finite(scale):
    m = api()
    z = (torch.ones(3, 17, 4, dtype=torch.float64) * scale).requires_grad_()
    out = m.MHPEIRALoss(4).double()(z)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and torch.isfinite(z.grad).all()


def test_nonfinite_input_rejected_before_ema_update():
    m = api()
    loss = m.MHPEIRALoss(4).double()
    z = sample()
    z[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        loss(z)
    assert loss.step.item() == 0


def test_svreg_floor_and_zero_variance_have_finite_gradients():
    m = api()
    regularizer = m.SVRegLoss(num_projections=128)
    z = torch.zeros(4, 17, 3, requires_grad=True)
    penalty = regularizer(z)
    penalty.backward()
    assert 0.99 < penalty.item() <= 1.0
    assert torch.isfinite(z.grad).all()
    gen = torch.Generator().manual_seed(21)
    assert regularizer(torch.randn(100, 17, 3, generator=gen) * 3) < 1e-5


def test_direct_hessian_matches_scalar_missing_mode_curvature():
    m = api()
    # Two equal views, variance one: rho=1; h=2*(.1-1/.1)=-19.8.
    s = torch.tensor([[-1., -1.], [1., 1.]], dtype=torch.float64).unsqueeze(-1)
    w = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    h = torch.autograd.functional.hessian(lambda a: m.direct_mh_peira_energy(s * a, horizons=(1,)), w)
    torch.testing.assert_close(h, torch.tensor(-19.8, dtype=torch.float64))


def test_multi_horizon_amplifies_population_persistence_separation():
    m = api()
    # Exact population covariances, avoiding a noisy ratio with near-zero denominator.
    gaps = []
    for horizon in (1, 8):
        n = torch.eye(2, dtype=torch.float64) * 2
        s = torch.diag(torch.tensor([2 * .99**horizon, 2 * .1**horizon], dtype=torch.float64))
        values = m.energy_from_moments(s, n, .1)["mode_scores"]
        gaps.append(values[0] - values[1])
    assert gaps[1] > gaps[0]


@pytest.mark.gpu
def test_gpu1_isolation():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    x = torch.ones(8, device="cuda:0")
    assert x.sum().item() == 8 and torch.cuda.current_device() == 0
    from mh_peira_svreg.gpu_isolation import verify_gpu1
    receipt = verify_gpu1()
    uuid = subprocess.check_output(["nvidia-smi", "--id=1", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    assert receipt["cuda_uuid"] == uuid
    assert uuid in receipt["process_listing"]
