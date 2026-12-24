import importlib


def report_api():
    module = importlib.import_module("experiments.linear_dynamics.report")
    assert callable(getattr(module, "frequency_statistics", None)), "frequency preservation analysis is missing"
    return module


def frequency_rows(score):
    return [dict(method=method, omega=omega, seed=seed, signal_r2=score) for method in ("sg", "svreg", "slow_svreg", "slow_svreg_gate1", "peira", "mh_peira_svreg") for omega in (.05, 1.) for seed in range(8)]


def test_equal_failure_is_not_frequency_preservation():
    summary = report_api().frequency_statistics(frequency_rows(0.))
    assert all(not row["preservation_supported"] for row in summary)


def test_frequency_gate_requires_absolute_recovery_at_low_and_high_frequencies():
    rows = frequency_rows(.8)
    assert all(row["preservation_supported"] for row in report_api().frequency_statistics(rows))
    for row in rows:
        if row["omega"] == .05 and row["method"] == "mh_peira_svreg":
            row["signal_r2"] = 0.
    summary = report_api().frequency_statistics(rows)
    assert not summary[0]["preservation_supported"]
    assert summary[1]["preservation_supported"]


def test_lockin_inference_requires_rank_matched_arm_selective_control():
    module = report_api()
    assert callable(getattr(module, "lockin_statistics", None))
    core = [dict(seed=seed, latent_dim=k, initialization="biased", method="svreg", arm_selective_persistent_loss=False) for k in (4, 6) for seed in range(20)]
    matched = [dict(row, initialization="matched_standard") for row in core]
    assert not any(r["supports_initialization_susceptibility"] for r in module.lockin_statistics(core, matched))
    for row in core:
        row["arm_selective_persistent_loss"] = True
    assert all(r["supports_initialization_susceptibility"] for r in module.lockin_statistics(core, matched))
