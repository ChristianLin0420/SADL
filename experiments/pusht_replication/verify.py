"""Independent cross-checks of released tables and matched comparisons."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("docs/mh_peira/gate2a2")


def verify():
    def read(name):
        return json.loads((BASE / f"{name}.json").read_text())

    def table(name):
        return pd.read_csv(BASE / f"{name}.csv")

    part = read("partition")
    assert len(set(part["clips"])) == 512
    assert len(set(part["clips"] + [t[0] for t in part["planning"]])) == 562
    assert not set(part["excluded"]).intersection(
        part["clips"] + [t[0] for t in part["planning"]]
    )
    keys = ["seed", "arm"]
    ends = table("endpoints").set_index(keys).sort_index()
    assert len(ends) == 50 and ends.index.is_unique and len(read("finals")) == 50
    training = read("training")
    assert len(training) == 60 and all(
        row["gpu"]["physical_gpu"] == 1 for row in training.values()
    )
    assert all(
        r["gpu"]["physical_gpu"] == 1 and r["config"]["receding_horizon"] == 1
        for r in read("planning").values()
    )
    assert len(read("planning")) == 50
    for key, record in read("finals").items():
        assert record["sha"] == training[key]["checkpoint"]
        assert record["active"] == dict(A=0, B=2509, C=5017, S=2509, E=2509)[key[-1]]
    traces = table("curves")
    assert len(traces) == 1050 and not traces.duplicated(keys + ["step"]).any()
    routes = table("routes")
    assert (
        len(routes) == 4800
        and not routes.duplicated(keys + ["site", "factor", "scene"]).any()
    )
    assert (routes.loc[routes.constant == 1, "jag"].isna()).all()
    scores = table("sensitivity")
    assert len(scores) == 900
    ridges = read("ridges")
    for site in "HZ":
        for target in ["agent", "block", "orientation"]:
            metric = site + "_" + target
            errors = np.array([x[metric] for x in ridges["scores"].values()])
            idx = np.argmin(errors.mean(axis=0)[::-1])
            assert ridges["chosen"][metric] == ridges["candidates"][::-1][idx]
            d = (
                scores[
                    (scores.site == site) & (scores.group == target) & scores.selected
                ]
                .set_index(keys)
                .sort_index()
            )
            assert len(d) == 50 and (d.ridge == ridges["chosen"][metric]).all()
            np.testing.assert_allclose(d.r2, ends[metric])
            if target != "orientation":
                sub = routes[(routes.site == site) & (routes.factor == target)]
                np.testing.assert_allclose(
                    sub.groupby(keys).relative_error.mean(), ends[metric + "_error"]
                )
                np.testing.assert_allclose(
                    sub.groupby(keys).constant.sum(), ends[metric + "_flat"]
                )
    act = table("actions")
    for test, n, metric in [("action", 512, "preference"), ("fork", 128, "assignment")]:
        d = act[act.test == test]
        assert len(d) == 50 * n
        for _, sub in d.groupby(keys):
            assert sub.episode.tolist() == part["clips"][:n]
        np.testing.assert_allclose(
            d.groupby(keys)[metric].mean(), ends[test + "_" + metric]
        )
    planner = table("planner")
    assert len(planner) == 2500
    for _, d in planner.groupby(keys):
        assert d[["episode", "start"]].values.tolist() == part["planning"]
    for k in ["success", "xy_error", "angle_error"]:
        np.testing.assert_allclose(planner.groupby(keys)[k].mean(), ends[k])
    comp = table("comparisons")
    for _, row in comp.iterrows():
        v = ends[row.metric].unstack()
        sign = -1 if row.metric.endswith(("error", "rmse")) else 1
        x = sign * (v.E - v[row.control]).values
        boot = np.random.default_rng(24680).choice(x, (10000, 10)).mean(1)
        np.testing.assert_allclose(
            [x.mean(), np.median(x), *np.quantile(boot, [0.025, 0.975])],
            [row["mean"], row["median"], row.lower, row.upper],
            atol=1e-12,
        )
        assert (x > 0).sum() == row.positive
    print(
        "Verified 60 training receipts, 50 endpoints, 1,050 snapshots, 4,800 routes, 32,000 action comparisons, 2,500 matched CEM trials and paired seed intervals."
    )


if __name__ == "__main__":
    verify()
