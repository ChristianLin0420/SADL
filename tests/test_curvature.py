import importlib
import importlib.util


def api():
    assert importlib.util.find_spec("experiments.linear_dynamics.run_curvature") is not None, "curvature experiment is missing"
    return importlib.import_module("experiments.linear_dynamics.run_curvature")


def test_control_incumbent_is_stationary_and_svreg_keeps_it_stable():
    result = api().population_curvature("svreg")
    assert result["gradient_norm"] < 1e-6
    assert result["object_hessian_min"] > 0
    assert not result["strict_saddle_evidence"]


def test_control_peira_has_verified_object_descent_direction():
    for objective in ("peira_only", "joint"):
        result = api().population_curvature(objective)
        assert result["gradient_norm"] < 1e-6
        assert result["object_hessian_min"] < 0
        assert result["finite_even_difference"] < 0
        assert result["strict_saddle_evidence"]
