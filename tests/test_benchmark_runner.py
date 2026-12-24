import importlib
import importlib.util
import json

import numpy as np
import pytest
import torch


def runner_api():
    assert importlib.util.find_spec("experiments.linear_dynamics.runner") is not None, "benchmark runner is missing"
    return importlib.import_module("experiments.linear_dynamics.runner")


def test_small_run_produces_records_and_resumes_without_overwriting(tmp_path):
    r = runner_api()
    from experiments.linear_dynamics.env import generate
    datasets = []
    for seed in (100, 101):
        train = generate(seed, 4, 40)
        datasets.append({name: generate(seed + i * 1000, 4, 40, mixing=train["mixing"]) for i, name in enumerate(("train", "validation", "probe_fit", "test"))})
    config = dict(steps=5, batch_size=4, lr=.003, svreg_weight=1., alpha=1., log_every=5)
    first = r.train_group(datasets, [100, 101], "mh_peira_svreg", 4, "biased", config, tmp_path, device="cpu")
    assert len(first) == 2
    assert {x["seed"] for x in first} == {100, 101}
    assert all(np.isfinite(x["object_r2"]) for x in first)
    assert all(x["initial_arm_share"] == pytest.approx(.99, abs=1e-5) for x in first)
    assert (tmp_path / "last.pt").exists() and (tmp_path / "contract.json").exists()
    before = (tmp_path / "metrics.jsonl").read_bytes()
    second = r.train_group(datasets, [100, 101], "mh_peira_svreg", 4, "biased", config, tmp_path, device="cpu")
    assert first == second and (tmp_path / "metrics.jsonl").read_bytes() == before
    changed = datasets[0]["train"]["actions"][0, 0, 0]
    datasets[0]["train"]["actions"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="contract"):
        r.train_group(datasets, [100, 101], "mh_peira_svreg", 4, "biased", config, tmp_path, device="cpu")
    datasets[0]["train"]["actions"][0, 0, 0] = changed
    label = datasets[0]["test"]["states"][0, 0, 2]
    datasets[0]["test"]["states"][0, 0, 2] += 1
    with pytest.raises(ValueError, match="contract"):
        r.train_group(datasets, [100, 101], "mh_peira_svreg", 4, "biased", config, tmp_path, device="cpu")
    datasets[0]["test"]["states"][0, 0, 2] = label
    with pytest.raises(ValueError, match="contract"):
        r.train_group(datasets, [100, 101], "mh_peira_svreg", 4, "biased", dict(config, steps=6), tmp_path, device="cpu")


def test_summary_uses_paired_seeds_and_reports_failures():
    r = runner_api()
    rows = []
    for seed in range(4):
        for method, value in (("svreg", .2), ("mh_peira_svreg", .8)):
            rows.append(dict(seed=seed, method=method, latent_dim=4, initialization="biased", object_r2=value, arm_r2=.9, status="complete"))
    summary = r.summarize(rows)
    assert summary["paired_object_improvement"][0]["mean"] == pytest.approx(.6)
    assert summary["paired_object_improvement"][0]["ci95"][0] > 0
    assert summary["failures"] == []


def test_recovery_requires_a_prior_loss_of_object_information():
    r = runner_api()
    state = {"first_loss_step": None, "recovery_step": None}
    r.track_recovery(state, .95, 0)
    assert state["recovery_step"] is None
    r.track_recovery(state, .2, 250)
    r.track_recovery(state, .8, 500)
    assert state["first_loss_step"] == 250 and state["recovery_step"] == 500


def test_first_acquisition_is_not_recovery():
    r = runner_api()
    state = {"first_loss_step": None, "recovery_step": None}
    r.track_recovery(state, .2, 0)
    r.track_recovery(state, .9, 250)
    assert state["recovery_step"] is None
    assert state["acquisition_step"] == 250


def test_checkpoint_embedded_contract_is_verified(tmp_path):
    r = runner_api()
    from experiments.linear_dynamics.env import generate
    train = generate(1, 2, 30)
    data = [{name: generate(1 + i, 2, 30, mixing=train["mixing"]) for i, name in enumerate(("train", "validation", "probe_fit", "test"))}]
    config = dict(steps=2, batch_size=2, lr=.003, svreg_weight=1., alpha=1., log_every=2)
    r.train_group(data, [1], "mh_peira_svreg", 4, "biased", config, tmp_path, device="cpu")
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=False)
    checkpoint["contract"]["method"] = "sg"
    torch.save(checkpoint, tmp_path / "last.pt")
    (tmp_path / "results.json").unlink()
    with pytest.raises(ValueError, match="checkpoint.*contract"):
        r.train_group(data, [1], "mh_peira_svreg", 4, "biased", config, tmp_path, device="cpu")


def test_interrupted_data_cache_is_regenerated_atomically(tmp_path):
    from experiments.linear_dynamics.run_lockin_benchmark import cached_splits
    (tmp_path / "data").mkdir()
    (tmp_path / "data/seed7.pkl").write_bytes(b"truncated")
    first = cached_splits(tmp_path, 7)
    second = cached_splits(tmp_path, 7)
    np.testing.assert_array_equal(first["test"]["observations"], second["test"]["observations"])
