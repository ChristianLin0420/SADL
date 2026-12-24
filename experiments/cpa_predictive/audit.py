"""CPU checks. No fitting or outcome-driven changes."""

from .verify import O, save
from .solver import solve
import json, numpy as np, pandas as pd
from collections import Counter


def controls():
    rows = []

    def check(name, val, expected):
        np.testing.assert_allclose(val, expected, atol=1.0e-9, rtol=0)
        rows.append(dict(test=name, observed=val, expected=expected))

    x = np.array([-1.0, 1.0, -1.0, 1.0])
    y = np.array([-1.0, -1.0, 1.0, 1.0])

    def score(z, t):
        p = z @ np.linalg.lstsq(z, t, rcond=None)[0]
        return np.mean(p**2)

    check("pure nuisance", score(x[:, None], y), 0.0)
    check("duplicated feature", score(np.c_[x, x], x), 1.0)
    check("erased direction", score(np.zeros((4, 1)), x), 0.0)
    check("rescaled span", score(np.c_[1000 * x, 0.001 * y], x + y), 2.0)
    check("vanishing amplitude raw MSE", np.mean((x * 0.001) ** 2), 1e-6)
    check("wrong correspondence", score(x[:, None], x[[0, 2, 1, 3]]), 0.0)
    check(
        "equal means hide modes",
        score(x[:, None], np.stack([1 + 0.5 * x, -1 - 0.5 * x]).mean(0)),
        0.0,
    )
    check(
        "second moment distinguishes modes", score(x[:, None], (1 + 0.5 * x) ** 2), 1.0
    )
    check("unseen command not identified", np.linalg.matrix_rank([[1, 0], [1, 0]]), 1)
    check("zero target", solve(0.01 * np.eye(2), -0.02 * np.eye(2))[1], -0.02)
    check(
        "insufficient single slot",
        solve(np.diag([0.01, -0.99]), np.diag([-0.02, 0.98]))[1],
        -0.005,
    )
    check(
        "finite stationary escape",
        solve(0.01 * np.eye(2), np.diag([-0.02, 0.98]))[0],
        0.01,
    )
    save("controls", rows)


def audit():
    controls()
    read = lambda p: json.loads(p.read_text())
    d = pd.read_csv(O / "decomposition.csv", dtype={"k": str})
    assert len(d) == 96
    np.testing.assert_allclose(d.alignment - d.cost, d.gain, atol=1.0e-9)
    f = pd.read_csv(O / "feasibility.csv")
    assert len(f) == 16
    orders = Counter(read(p)["physical_gpu"] for p in O.glob("*device.json"))
    assert orders == {0: 20, 1: 20}
    assert len((O / "cache.sha256").read_text().splitlines()) == 399
    assert len(list(O.glob("risk_*.npz"))) == 80
    assert len(list(O.glob("compiled_*_scores.npz"))) == 28
    assert len(list(O.glob("decision_*.npz"))) == 44
    a = pd.read_csv(O / "commands.csv")
    for _, r in f.iterrows():
        n = f"{r.seed}_{r.phase}"
        assert max(read(O / f"decision_{n}_original.json")["check"].values()) == 0
        assert np.load(O / f"{n}_map.npz")["err"] < 1e-6
        assert np.load(O / f"compiled_{n}.npz")["weight"].shape == (192, 2048)
        for target, value in [
            ("state", r.actual_state),
            ("interaction", r.actual_interaction),
        ]:
            x = (
                d[(d.seed == r.seed) & (d.k == r.phase) & (d.target == target)]
                .set_index("method")
                .gain
            )
            np.testing.assert_allclose(x.joint - x.original, value, atol=1e-8, rtol=0)
        if r.phase == "101":
            np.testing.assert_allclose(
                a[a.seed == r.seed].delta.sum(), r.actual_interaction, atol=1e-8
            )
            x = np.load(O / f"risk_{n}_main.npz")
            np.testing.assert_allclose(
                x["risk"][:, 1],
                x["risk"][:, list(x["names"]).index("interaction")],
                atol=1e-8,
            )
    assert read(O / "decision.json")["passed"] == int(f[f.phase == "101"].passes.sum())
    print(
        "Passed controls, assignment, replay, fold, decomposition and command checks."
    )


if __name__ == "__main__":
    audit()
