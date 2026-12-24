import importlib
import importlib.util

import numpy as np
import pytest
import torch


def env_api():
    assert importlib.util.find_spec("experiments.linear_dynamics.env") is not None, "synthetic environment is missing"
    return importlib.import_module("experiments.linear_dynamics.env")


def probes_api():
    assert importlib.util.find_spec("mh_peira_svreg.spectral_probes") is not None, "probes are missing"
    return importlib.import_module("mh_peira_svreg.spectral_probes")


def test_synthetic_dynamics_and_mixing_are_reproducible():
    e = env_api()
    a, b = e.generate(42, 64, 257, radius=.35), e.generate(42, 64, 257, radius=.35)
    np.testing.assert_array_equal(a["observations"], b["observations"])
    np.testing.assert_allclose(a["mixing"].T @ a["mixing"], np.eye(8), atol=1e-6)
    assert a["observations"].shape == (64, 257, 32)
    s, actions = a["states"], a["actions"]
    residual = s[:, 1:, :2] - .92 * s[:, :-1, :2] - .35 * actions
    assert abs(residual.std() - .05) < .005
    residual = s[:, 1:, 4:] - .2 * s[:, :-1, 4:]
    assert abs(residual.std() - 1.5) < .03


def test_contact_only_action_changes_object():
    e = env_api()
    a = e.generate(12, 128, 129, radius=.35)
    s = a["states"]
    residual = s[:, 1:, 2:4] - .995 * s[:, :-1, 2:4] - .35 * a["actions"] * a["contacts"][..., None]
    assert abs(residual.std() - .01) < .002


def test_calibration_and_episode_splits():
    e = env_api()
    splits = e.make_splits(71, train_episodes=16, eval_episodes=4, length=129)
    assert abs(splits["calibration"]["rate"] - .05) < .015
    assert len({splits[k]["source_seed"] for k in ("train", "validation", "probe_fit", "test")}) == 4
    assert not np.array_equal(splits["train"]["states"][0], splits["test"]["states"][0])
    np.testing.assert_array_equal(splits["train"]["mixing"], splits["test"]["mixing"])


def test_biased_initialization_has_measured_99_1_subspace_energy():
    e = env_api()
    data = e.generate(3, 2, 20)
    w = e.initial_encoder(8, 4, data["mixing"], "biased")
    projections = w @ data["mixing"]
    assert projections[:, :2].square().sum() / projections.square().sum() == pytest.approx(.99, abs=1e-6)
    assert projections[:, 2:4].square().sum() / projections.square().sum() == pytest.approx(.01, abs=1e-6)


def test_matched_initialization_changes_incumbency_without_distractor_or_rank_change():
    e = env_api()
    mixing = e.generate(3, 2, 20)["mixing"]
    biased = e.initial_encoder(8, 4, mixing, "biased") @ mixing
    matched = e.initial_encoder(8, 4, mixing, "matched_standard") @ mixing
    assert matched[:, :2].square().sum() / matched.square().sum() == pytest.approx(.5, abs=1e-6)
    assert matched[:, 4:].norm() < 1e-6
    assert torch.linalg.matrix_rank(matched[:, :4]) == torch.linalg.matrix_rank(biased[:, :4]) == 4


def test_heldout_probes_detect_signal_and_ignore_constant_latent():
    p = probes_api()
    rng = np.random.default_rng(20)
    fit, test = rng.normal(size=(300, 4)), rng.normal(size=(300, 4))
    assert p.heldout_r2(fit, fit, test, test) > .999
    assert p.heldout_r2(np.zeros_like(fit), fit, np.zeros_like(test), test) < .01
    assert p.heldout_r2(rng.normal(size=fit.shape), fit, rng.normal(size=test.shape), test) < .1


def test_spectral_and_geometry_metrics_handle_collapse():
    p = probes_api()
    assert p.effective_rank(np.zeros((100, 3))) == 0
    assert np.isnan(p.jaggedness(np.zeros((20, 3))))
    line = np.stack([np.arange(40), np.arange(40)], axis=-1).astype(float)
    assert p.jaggedness(line) == pytest.approx(1.)
