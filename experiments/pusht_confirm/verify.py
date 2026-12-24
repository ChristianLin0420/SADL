"""Independently check the portable evidence without any model or data files."""

from pathlib import Path
import hashlib
import json
import numpy as np
from .device import owner
import pandas as pd

ROOT = Path("docs/mh_peira/gate2a4")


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
    assert part["eligible"] == 198 and len(set(part["clips"] + planning)) == 198
    assert not set(part["clips"] + planning) & set(part["excluded"])
    assert sha(ROOT / "development.json") == read("freeze")["dev"]
    assert sha(ROOT / "poses.json") == part["poses"]
    assert sha(ROOT / "finals.json") == read("eval_freeze")["inputs"]
    assert sha(ROOT / "freeze.json") == read("eval_freeze")["train"]
    for k in ["partition", "ridges"]:
        assert sha(ROOT / (k + ".json")) == read("freeze")[k]
    for k in ["freeze", "eval_freeze"]:
        for name, h in read(k)["source" if k == "eval_freeze" else "sources"].items():
            assert sha(name) == h, name
    keys = {f"{s}_{a}" for s in range(4200, 4210) for a in "AEML"}
    for k in ["plans", "measurements", "training", "planning", "finals"]:
        assert set(read(k)) == keys
    train = read("training")
    plan = read("planning")
    finals = read("finals")
    for key in keys:
        assert (
            train[key]["gpu"]["physical_gpu"]
            == plan[key]["gpu"]["physical_gpu"]
            == owner(int(key[:4]))
        )
        assert finals[key]["initial"] == finals[key[:4] + "_A"]["initial"]
        assert finals[key]["first"] == finals[key[:4] + "_A"]["first"]
        assert all(np.isfinite(val) for val in finals[key]["first"].values())
        assert finals[key]["initial"]["device"] == owner(int(key[:4]))
        assert train[key]["gpu"]["cuda_uuid"] == plan[key]["gpu"]["cuda_uuid"]
        assert train[key]["checkpoint"] == finals[key]["sha"]
        assert finals[key]["order"] == finals[key[:4] + "_A"]["order"]
        assert plan[key]["config"]["receding_horizon"] == 1
        assert finals[key]["active"] == dict(A=0, E=2509, M=2509, L=2509)[key[-1]]
    doses = table("exposure")
    np.testing.assert_allclose(doses[doses.arm.isin(list("EML"))].nominal, 2509)
    for k, n in dict(
        endpoints=40,
        planner=2000,
        actions=11040,
        routes=3840,
        curves=840,
        sensitivity=720,
        support=25090,
    ).items():
        assert len(table(k)) == n, k
    x = table("endpoints")
    b = table("balance")
    h = table("histograms")
    hist = h[h.matched == 1].pivot(
        index=["seed", "factor", "left"], columns="arm", values="count"
    )
    np.testing.assert_array_equal(hist.M, hist.L)
    np.testing.assert_allclose((b.mean_M - b.mean_L) / b.pooled_sd, b.smd, atol=1e-12)
    counts = table("support").groupby("seed").kept
    for row in b.itertuples():
        assert (
            row.kept == counts.sum()[row.seed] and row.minimum == counts.min()[row.seed]
        )
        assert hist.loc[(row.seed, row.factor), "M"].sum() == row.kept
    decision = decide(x, b)
    saved = read("decision")
    for u, v in zip(decision["flags"], saved["flags"]):
        np.testing.assert_allclose(u["drop"], v["drop"])
        u["drop"] = v["drop"]
    assert decision == saved
    audit = table("cem_audit")
    assert (
        (audit.episodes == 50).all()
        and (audit.gpu == audit.seed.map(owner)).all()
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
        assert d.episode.tolist() == part["clips"][: 128 if test == "fork" else 148]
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
        "Verified protocol, device, endpoint and evaluation records, 40 models, 2000 CEM trials, 3840 routes and",
        len(stats),
        "paired intervals.",
    )


if __name__ == "__main__":
    main()
