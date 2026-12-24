"""Independently check the portable evidence without any model or data files."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path("docs/mh_peira/gate2a3")


def read(k):
    return json.loads((ROOT / (k + ".json")).read_text())


def table(k):
    return pd.read_csv(ROOT / (k + ".csv"), float_precision="round_trip")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from .rules import decide

    part = read("partition")
    planning = [e for e, _ in part["planning"]]
    assert part["eligible"] == 760 and len(set(part["clips"] + planning)) == 562
    assert not set(part["clips"] + planning) & set(part["excluded"])
    assert sha(ROOT / "validation.csv") == read("diagnostic")["validation"]
    assert sha(ROOT / "poses.json") == part["poses"]
    assert sha(ROOT / "finals.json") == read("eval_freeze")["inputs"]
    assert sha(ROOT / "freeze.json") == read("eval_freeze")["train"]
    for k in ["partition", "diagnostic", "ridges"]:
        assert sha(ROOT / (k + ".json")) == read("freeze")[k]
    for k in ["freeze", "eval_freeze"]:
        for name, h in read(k)["source" if k == "eval_freeze" else "sources"].items():
            assert sha(name) == h, name
    keys = {f"{s}_{a}" for s in range(4100, 4110) for a in "AESCWD"}
    for k in ["plans", "measurements", "training", "planning", "finals"]:
        assert set(read(k)) == keys
    train = read("training")
    plan = read("planning")
    finals = read("finals")
    for key in keys:
        assert (
            train[key]["gpu"]["physical_gpu"] == plan[key]["gpu"]["physical_gpu"] == 1
        )
        assert train[key]["checkpoint"] == finals[key]["sha"]
        assert finals[key]["order"] == finals[key[:4] + "_A"]["order"]
        assert plan[key]["config"]["receding_horizon"] == 1
        assert (
            finals[key]["active"]
            == dict(A=0, E=2509, S=2509, W=2509, C=5017, D=3512)[key[-1]]
        )
    doses = table("exposure")
    np.testing.assert_allclose(doses[doses.arm.isin(list("EWSD"))].nominal, 2509)
    for k, n in dict(
        endpoints=60,
        planner=3000,
        actions=38400,
        routes=5760,
        curves=1260,
        sensitivity=1080,
        validation=540,
    ).items():
        assert len(table(k)) == n, k
    x = table("endpoints")
    decision = decide(x)
    saved = read("decision")
    for u, v in zip(decision["flags"], saved["flags"]):
        np.testing.assert_allclose(u["drop"], v["drop"])
        u["drop"] = v["drop"]
    assert decision == saved
    audit = table("cem_audit")
    assert (
        (audit.episodes == 50).all()
        and (audit.gpu == 1).all()
        and (audit.solves == 10).all()
    )
    assert (audit.candidates == audit.calls * 300).all()
    pd.testing.assert_series_equal(
        audit.set_index(["seed", "arm"]).success.sort_index(),
        table("planner").groupby(["seed", "arm"]).success.sum(),
    )
    for row in table("conditional").itertuples():
        k = row.metric
        if k not in ("success", "xy_error", "angle_error"):
            continue
        a, b = row.contrast
        m = table("planner").pivot_table(
            index="episode", columns="arm", values=k, aggfunc="mean"
        )
        eff = (m[a] - m[b]).to_numpy() * (1 if k == "success" else -1)
        ix = np.random.default_rng(24680).integers(0, 50, (10000, 50))
        np.testing.assert_allclose(
            [row.lower, row.upper],
            np.percentile(eff[ix].mean(1), [2.5, 97.5]),
            atol=1e-12,
        )
    z = x.set_index(["seed", "arm"])
    for key, d in table("planner").groupby(["seed", "arm"]):
        assert d[["episode", "start"]].values.tolist() == part["planning"]
        for m in ["success", "xy_error", "angle_error"]:
            np.testing.assert_allclose(d[m].mean(), z.loc[key, m])
    for (s, a, test), d in table("actions").groupby(["seed", "arm", "test"]):
        assert d.episode.tolist() == part["clips"][: 128 if test == "fork" else 512]
        k = "assignment" if test == "fork" else "preference"
        np.testing.assert_allclose(d[k].mean(), z.loc[(s, a), test + "_" + k])
    for (s, a, site, factor), d in table("routes").groupby(
        ["seed", "arm", "site", "factor"]
    ):
        assert sorted(d.scene) == list(range(24))
        np.testing.assert_allclose(
            d.relative_error.mean(), z.loc[(s, a), site + "_" + factor + "_error"]
        )
    stats = table("comparisons").set_index(["contrast", "metric"])
    ids = np.random.default_rng(24680).integers(0, 10, (10000, 10))
    for (c, m), d in table("paired_seeds").groupby(["contrast", "metric"]):
        field = x.pivot(index="seed", columns="arm", values=m)
        v = (field[c[0]] - field[c[1]]).to_numpy()
        if m in ["energy", "fork_rmse"] or m.endswith(("_error", "_flat")):
            v = -v
        np.testing.assert_allclose(d.effect, v, atol=1e-12)
        np.testing.assert_allclose(
            d.leave_out, [(v.sum() - u) / 9 for u in v], atol=1e-12
        )
        lo, hi = np.percentile(v[ids].mean(1), [2.5, 97.5])
        row = stats.loc[(c, m), :]
        np.testing.assert_allclose(
            row[["mean", "median", "lower", "upper"]],
            [v.mean(), np.median(v), lo, hi],
            atol=1e-12,
        )
    print(
        "Verified protocol, device, endpoint and evaluation records, 60 models, 3000 CEM trials, 5760 routes and",
        len(stats),
        "paired intervals.",
    )


if __name__ == "__main__":
    main()
