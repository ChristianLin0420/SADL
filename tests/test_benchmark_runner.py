import importlib
import importlib.util
import json

import numpy as np
import pytest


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
    assert state == {"first_loss_step": 250, "recovery_step": 500}
