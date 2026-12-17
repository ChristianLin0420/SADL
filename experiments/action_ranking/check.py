"""Verify the archived rankings, simulator metrics and crossed primary interval."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

OUT = Path("docs/mh_peira/action_ranking")


def load(n):
    return json.loads((OUT / (n + ".json")).read_text())


def main():
    tasks = load("design")["tasks"]
    selection = load("selection")
    assert len(tasks) == len({r["ep"] for r in tasks}) == 56
    with np.load(OUT / "candidate_bank.npz") as bank:
        distance = np.linalg.norm(
            bank["pos"] - bank["target"][:, None, None, :], axis=-1
        )
        assert distance.shape == (56, 136, 25) and np.max(distance[:, 128, -1]) < 0.04
        assert np.max(np.abs(bank["raw"])) <= 1
    for split in ["val", "test"]:
        d = pd.read_csv(OUT / f"ranking_{split}.csv")
        order = [r["id"] for r in tasks if r["split"] == split]
        assert len(d) == 60 * len(order) * 10
        with np.load(OUT / "scores.npz") as scores:
            for (seed, arm), group in d.groupby(["seed", "arm"]):
                key = f"{seed}_{arm}"
                pred, enc, xyz, enc_xyz, *_ = (
                    scores[split + "_" + key].transpose(1, 0, 2).astype(float)
                )
                a, b = selection["scales"][key]
                metrics = {
                    "latent": pred,
                    "encoded": enc,
                    "xyz": xyz,
                    "encoded_xyz": enc_xyz,
                    "blend": 0.5 * (pred / a + xyz / b),
                }
                for (subset, metric), g in group.groupby(["subset", "score"]):
                    g = g.set_index("task").loc[order]
                    n = 128 if subset == "common" else 136
                    ix = metrics[metric][:, :n].argmin(1)
                    np.testing.assert_array_equal(g.selected, ix)
                    e = distance[order, ix]
                    ref = distance[order, :n, -1].min(1)
                    np.testing.assert_allclose(
                        g.regret_cm, (e[:, -1] - ref) * 100, atol=1e-7
                    )
                    np.testing.assert_array_equal(g.hit, e.min(1) <= 0.04)
                    assert (g.physical_regret_m2 <= g.span_bound_m2 + 1e-8).all()
    df = pd.read_csv(OUT / "control.csv")
    assert len(df) == 1536
    with np.load(OUT / "control_traces.npz") as tr:
        for (seed, arm, method), g in df.groupby(["seed", "arm", "method"]):
            key = f"{seed}_{arm}_{int(method=='modified')}"
            assert int(tr[key + "_gpu"]) == 0
            g = g.set_index("task").loc[tr[key + "_tasks"]]
            err = np.linalg.norm(
                tr[key + "_tr"] - tr[key + "_goal"][:, None, :], axis=-1
            )
            lens = np.isfinite(err).sum(1)
            final = err[np.arange(len(err)), lens - 1]
            np.testing.assert_array_equal(lens, g.steps)
            np.testing.assert_allclose(100 * final, g.terminal_cm, atol=1e-7)
            np.testing.assert_array_equal(np.any(err <= 0.04, axis=1), g.success)
            assert np.all(np.sum(err <= 0.04, axis=1) <= 1)
    z = df.query("arm=='L'").pivot(
        index="seed", columns=["method", "task"], values="success"
    )
    gap = (z.modified - z.ordinary).values
    rng = np.random.default_rng(24681)
    n, m = gap.shape
    i = rng.integers(n, size=(10000, n))
    j = rng.integers(m, size=(10000, m))
    lo, hi = np.quantile(gap[i[:, :, None], j[:, None, :]].mean((1, 2)), [0.025, 0.975])
    summary = load("decision")["primary"]
    np.testing.assert_allclose(
        [gap.mean(), lo, hi], [summary[k] for k in ["mean", "lo", "hi"]]
    )
    print(
        "Verified all archived fixed-bank choices, physical regrets, 1,536 first-hit traces and primary crossed interval."
    )


if __name__ == "__main__":
    main()
