"""Audit the review tables without server data, model files or CUDA."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.pusht.design import paired

ROOT = Path("docs/mh_peira/pusht_evidence")


def verify():
    def read(name):
        return json.loads((ROOT / (name + ".json")).read_text())

    def table(name):
        return pd.read_csv(ROOT / (name + ".csv"))

    keys = ["method", "seed"]
    r = table("routes")
    assert (
        len(r) == 21 * 96 and not r.duplicated(keys + ["factor", "site", "scene"]).any()
    )
    assert (r.distinct.between(1, 41) & (r.constant == (r.distinct == 1))).all()
    assert r.loc[r.constant == 1, "jag"].isna().all()
    v = table("validation")
    assert len(v) == 441 and not v.duplicated(keys + ["step"]).any()
    t = table("endpoints").set_index(keys).sort_index()
    assert len(t) == 21 and t.index.is_unique
    check = table("robustness")
    assert len(check) == 63
    np.testing.assert_allclose(
        check[check.ridge == 0.001].set_index(keys).sort_index()[["agent", "block"]],
        t[["Z_agent", "Z_block"]],
        atol=1e-6,
    )
    q = table("actions")
    assert len(q) == 21 * 640
    for kind, metric, num in [
        ("action", "preference", 512),
        ("fork", "assignment", 128),
    ]:
        block = q[q.test == kind]
        assert (block.groupby(keys).episode.nunique() == num).all()
        np.testing.assert_allclose(
            block.groupby(keys)[metric].mean(), t[kind + "_" + metric]
        )
    plans = table("planner")
    assert (
        len(plans) == 1050 and not plans.duplicated(keys + ["cadence", "episode"]).any()
    )
    assert len(plans[["episode", "start"]].drop_duplicates()) == 50
    for cadence in [5, 25]:
        group = plans[plans.cadence == cadence].groupby(keys)
        assert (group.size() == 50).all()
        np.testing.assert_allclose(
            group.success.mean(), t["success" + str(cadence)].dropna()
        )
    for name, stats in read("paired").items():
        if "success5" in stats:
            arr = [
                plans[(plans.method == m) & (plans.cadence == 5)]
                .success.to_numpy(dtype=float)
                .reshape(3, 50)
                for m in name.split("-")
            ]
            assert paired(*arr) == stats["success5"]
    trials = read("planner_receipts")
    assert len(trials) == 21 and all(
        x["gpu"]["physical_gpu"] == 1 for x in trials.values()
    )
    receipts = read("receipts")
    assert len(receipts) == 27
    assert all(
        d["gpu"]["physical_gpu"] == 1 and d["jitter"] == 0 for d in receipts.values()
    )
    assert all(
        d["active"] == 2509 and d["export_drift"] <= 1e-5
        for k, d in receipts.items()
        if k.startswith("early/")
    )
    assert not read("original_results")["screen_pass"]
    assert len(list((ROOT / "figures").glob("*.svg"))) == 8
    print(
        "Verified 27 checkpoints, 21 endpoints, 441 snapshots, 2016 route measurements, 13440 action evaluations and 1050 CEM trials."
    )


if __name__ == "__main__":
    verify()
