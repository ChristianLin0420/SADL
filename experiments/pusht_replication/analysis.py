"""Preregistered seed-paired estimates. Never pool poses as replicas."""

from pathlib import Path
import shutil
import json
import numpy as np
import pandas as pd
import torch
from experiments.pusht.design import validate_rows, classify
from .design import OUT, SEEDS, ARMS, read, digest

DEST = Path("docs/mh_peira/gate2a2")
KEYS = [f"{seed}_{arm}" for seed in SEEDS for arm in ARMS]


def summarize(delta):
    delta = np.asarray(delta, float)
    assert delta.shape == (10,) and np.isfinite(delta).all()
    idx = np.random.default_rng(24680).integers(0, 10, (10000, 10))
    lo, hi = np.quantile(delta[idx].mean(1), [0.025, 0.975])
    leave = (delta.sum() - delta) / 9
    return dict(
        mean=delta.mean(),
        median=np.median(delta),
        sd=delta.std(ddof=1),
        lower=lo,
        upper=hi,
        positive=int((delta > 0).sum()),
        loo_min=leave.min(),
        loo_max=leave.max(),
    )


def episode_interval(delta):
    assert delta.shape[0] == 10
    n = delta.shape[1]
    idx = np.random.default_rng(24680).integers(0, n, (10000, n))
    lo, hi = np.quantile(delta.mean(0)[idx].mean(1), [0.025, 0.975])
    return dict(mean=delta.mean(), lower=lo, upper=hi)


def events(trace, factor):
    other = "agent" if factor == "block" else "block"
    target = [c[factor] for c in trace]
    first = lost = recovered = None
    for j in range(1, len(trace)):
        if first is None and min(target[j - 1 : j + 1]) >= 0.7:
            first = trace[j]["pct"]
        if (
            first is not None
            and lost is None
            and max(target[j - 1 : j + 1]) < 0.7
            and min(c[other] for c in trace[j - 1 : j + 1]) >= 0.7
        ):
            lost = trace[j]["pct"]
        if (
            lost is not None
            and recovered is None
            and min(min(c[factor], c[other]) for c in trace[j - 1 : j + 1]) >= 0.7
        ):
            recovered = trace[j]["pct"]
    mid = (
        trace[:11]
        if factor == "block"
        else [dict(c, block=c["agent"], agent=c["block"]) for c in trace[:11]]
    )
    return dict(
        factor=factor,
        acquired=first,
        lost=lost,
        recovered=recovered,
        mid=classify(mid),
        broad_end=all(max(c["agent"], c["block"]) < 0.7 for c in trace[-2:]),
    )


def training():
    finals = read(OUT / "finals.json")
    receipts = {}
    curves = []
    histories = []
    gradients = []
    for key in KEYS + [f"{s}_parent" for s in SEEDS]:
        d = OUT / key
        seed, a = key.split("_")
        label = dict(seed=int(seed), arm=a)
        done = read(d / "complete.json")
        assert digest(d / "last.pt") == done["checkpoint"]
        assert done["gpu"]["physical_gpu"] == 1
        receipts[key] = done
        if a == "parent":
            continue
        trace = read(d / "curve.json")
        expected = finals[key]
        assert expected["sha"] == done["checkpoint"] and expected["curve"] == digest(
            d / "curve.json"
        )
        assert expected["weights"] == digest(d / "exports/pusht/weights_epoch_1.pt")
        assert [r["pct"] for r in trace] == list(range(0, 101, 5))
        if a in ("A", "B"):
            assert trace[:11] == read(OUT / f"{seed}_parent/curve.json")
            assert read(d / "fork.json") == dict(
                sha=read(OUT / f"{seed}_parent/complete.json")["checkpoint"],
                adam=[2508],
                ema=0,
                step=2508,
            )
        for row in trace:
            curves.append(
                dict(
                    **label,
                    **{
                        k: row[k]
                        for k in ("step", "pct", "agent", "block", "rank", "energy")
                    },
                    H_agent=np.mean(row["encoder"][:2]),
                    H_block=np.mean(row["encoder"][2:4]),
                )
            )
        for factor in ["block", "agent"]:
            histories.append(dict(**label, **events(trace, factor)))
        logs = torch.load(d / "last.pt", map_location="cpu", weights_only=False)["logs"]
        for row in logs:
            if "aux_grad" in row:
                gradients.append(
                    dict(
                        **label,
                        **{
                            k: row[k]
                            for k in (
                                "step",
                                "base_grad",
                                "aux_grad",
                                "weighted_grad",
                                "raw_ratio",
                                "norm",
                                "condition",
                            )
                        },
                    )
                )
    return receipts, curves, histories, gradients


def write_json(name, obj):
    (DEST / (name + ".json")).write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    receipts, curves, histories, gradients = training()
    endpoints = []
    routes = []
    sensitivity = []
    trials = []
    episodes = []
    costs = {}
    mhash = read(OUT / "measurements.json")
    phash = read(OUT / "plans.json")
    part = read(OUT / "partition.json")
    cubes = {}
    for key in KEYS:
        d = OUT / key
        seed, a = key.split("_")
        label = dict(seed=int(seed), arm=a)
        assert mhash[key] == digest(d / "metrics.json") and phash[key] == digest(
            d / "planning.json"
        )
        m = read(d / "metrics.json")
        p = read(d / "planning.json")
        validate_rows(p["rows"], part["planning"])
        assert (
            p["gpu"]["physical_gpu"] == 1
            and len(p["rows"]) == 50
            and p["config"]["receding_horizon"] == 1
        )
        costs[key] = {k: v for k, v in p.items() if k != "rows"}
        trials += [dict(**label, **v) for v in p["rows"]]
        routes += [dict(**label, **v) for v in m["routes"]]
        sensitivity += [dict(**label, **v) for v in m["sensitivity"]]
        row = dict(**label, **m["scores"])
        for name in ("action", "fork"):
            data = m[name]
            assert data["episode"] == part["clips"][: 512 if name == "action" else 128]
            episodes += pd.DataFrame(data).assign(**label, test=name).to_dict("records")
            for k, vals in data.items():
                if "episode" not in k:
                    row[name + "_" + k] = np.mean(vals)
                    cubes.setdefault((a, name + "_" + k), []).append(vals)
        row["fork_rmse"] = np.sqrt(row["fork_differential_sq"] / row["fork_null_sq"])
        for k in ("success", "xy_error", "angle_error"):
            vals = [v[k] for v in p["rows"]]
            row[k] = np.mean(vals)
            cubes.setdefault((a, k), []).append(vals)
        endpoints.append(row)
    t = pd.DataFrame(endpoints)
    means = t.groupby("arm").mean(numeric_only=True).drop(columns="seed")
    means.to_csv(DEST / "means.csv")
    comparisons = []
    by_seed = []
    conditional = []
    # Positive means better for E, including for errors.
    directions = dict(
        Z_agent_error=-1,
        Z_block_error=-1,
        H_agent_error=-1,
        H_block_error=-1,
        Z_agent=1,
        Z_block=1,
        Z_orientation=1,
        action_preference=1,
        fork_assignment=1,
        action_displacement_error=-1,
        fork_rmse=-1,
        success=1,
        xy_error=-1,
        angle_error=-1,
    )
    for control in "ASBC":
        for metric, sign in directions.items():
            val = t.pivot(index="seed", columns="arm", values=metric)
            assert val.index.tolist() == list(SEEDS)
            delta = sign * (val.E - val[control]).values
            comparisons.append(dict(control=control, metric=metric, **summarize(delta)))
            by_seed.extend(
                dict(
                    control=control,
                    metric=metric,
                    seed=seed,
                    gain=g,
                    leave_out=(delta.sum() - g) / 9,
                )
                for seed, g in zip(SEEDS, delta)
            )
            if ("E", metric) in cubes:
                dif = sign * (
                    np.array(cubes["E", metric], float)
                    - np.array(cubes[control, metric], float)
                )
                np.testing.assert_allclose(dif.mean(1), delta, atol=1e-9)
                conditional.append(
                    dict(
                        control=control,
                        metric=metric,
                        wins=int((dif > 0).sum()),
                        losses=int((dif < 0).sum()),
                        ties=int((dif == 0).sum()),
                        **episode_interval(dif),
                    )
                )
    pusher = {
        row["control"]: bool(
            row["mean"] >= 0.05 and row["positive"] >= 7 and row["lower"] > 0
        )
        for row in comparisons
        if row["metric"] == "Z_agent_error"
    }
    delta = means.loc["E"] - means.loc["A"]
    guards = dict(
        block_error=bool(delta.Z_block_error <= 0.05),
        block_position=bool(delta.Z_block >= -0.05),
        orientation=bool(delta.Z_orientation >= -0.05),
        planning=bool(delta.success >= -0.05),
    )
    checks = dict(
        primary=pusher["A"] and pusher["S"],
        timing=pusher["B"],
        assignment=bool(delta.fork_assignment > 0),
        guards=guards,
        contrasts=pusher,
    )
    checks["screen"] = (
        checks["primary"] and checks["assignment"] and all(guards.values())
    )
    assert len(routes) == 4800 and len(trials) == 2500 and len(episodes) == 32000
    for name, rows in dict(
        endpoints=endpoints,
        routes=routes,
        sensitivity=sensitivity,
        planner=trials,
        actions=episodes,
        comparisons=comparisons,
        paired_seeds=by_seed,
        conditional=conditional,
        curves=curves,
        events=histories,
        gradients=gradients,
    ).items():
        pd.DataFrame(rows).to_csv(DEST / (name + ".csv"), index=False)
    write_json("training", receipts)
    write_json("planning", costs)
    write_json("decision", checks)
    for name in (
        "freeze",
        "partition",
        "development",
        "ridges",
        "finals",
        "parents",
        "eval_freeze",
        "measurements",
        "plans",
    ):
        shutil.copyfile(OUT / (name + ".json"), DEST)
    shutil.copyfile(OUT / "tests.log", DEST)
    print(
        means[
            [
                "Z_agent_error",
                "Z_block_error",
                "Z_agent",
                "Z_block",
                "Z_orientation",
                "fork_assignment",
                "success",
            ]
        ].round(4)
    )
    print(checks, flush=True)


if __name__ == "__main__":
    main()
