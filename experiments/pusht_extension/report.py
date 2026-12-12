"""Collate the three fixed seeds. Never pool them as independent tasks."""

import argparse
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .train import OUT, ROOT, SEEDS, read, freeze, digest
from experiments.pusht.design import validate_rows, paired, recovery

DEST = Path(os.environ.get("PUSHT_EVIDENCE_DIR", "docs/mh_peira/pusht_evidence"))
METHODS = {
    "A": "original",
    "B": "original",
    "C": "original",
    "E": "early",
    "SA": "stress",
    "SB": "stress",
    "SC": "stress",
}


def collate(original_only=False):
    dest = OUT / "interim" if original_only else DEST
    dest.mkdir(parents=True, exist_ok=True)
    results, curves, scenes, episodes, plans, states = [], [], [], [], [], []
    orig = read(ROOT / "review/metrics.json")
    ids = read(OUT / "diagnostics/original/inputs.json")
    raw = {}
    methods = list(METHODS)[: 3 if original_only else 7]
    for method in methods:
        mode = METHODS[method]
        path = ROOT if mode == "original" else OUT / mode
        folder = OUT / "diagnostics" / mode
        assert ids == read(folder / "inputs.json")
        for seed in SEEDS:
            key = f"{seed}_{'C' if method == 'E' else method[-1]}"
            d = read(folder / (key + ".json"))
            raw[method, seed] = d
            probe = orig[key] if mode == "original" else d["probe"]
            label = dict(method=method, seed=seed)
            m = dict(
                **label, **{k: d[k] for k in ["energy", "excitation", "transmission"]}
            )
            m.update(
                {
                    k: probe[k]
                    for k in [
                        "incremental",
                        "moving_error",
                        "still_error",
                        "matched_block_error",
                        "agent_rho",
                        "block_rho",
                    ]
                }
            )
            for site in ("H", "Z"):
                for k, val in d[site].items():
                    if k.endswith("_routes"):
                        factor = k.split("_")[0]
                        for j, row in enumerate(val):
                            scenes.append(
                                dict(**label, site=site, factor=factor, scene=j, **row)
                            )
                        for statistic in val[0]:
                            series = [
                                row[statistic]
                                for row in val
                                if row[statistic] is not None
                            ]
                            m[f"{site}_{factor}_{statistic}"] = (
                                np.mean(series) if series else np.nan
                            )
                    else:
                        m[f"{site}_{k}"] = val
            for test in ["action", "fork"]:
                assert d[test]["episode"] == ids["episodes"][: len(d[test]["episode"])]
                for k, x in d[test].items():
                    if "episode" not in k:
                        m[test + "_" + k] = np.mean(x)
                episodes.extend(
                    pd.DataFrame(d[test]).assign(test=test, **label).to_dict("records")
                )
            m["fork_relative_rmse"] = np.sqrt(
                m["fork_differential_sq"] / m["fork_null_sq"]
            )
            for cadence, name in ((25, "planning"), (5, "primitive5")):
                if mode == "stress" or (mode == "early" and cadence == 25):
                    continue
                data = read(
                    (ROOT / "review" if mode == "original" else path) / (name + ".json")
                )[f"{seed}_{method}"]
                rows = data["rows"]
                validate_rows(rows, read(ROOT / "data.json")["test"])
                assert len(rows) == 50 and data["gpu"]["physical_gpu"] == 1
                plans.extend(dict(**label, cadence=cadence, **row) for row in rows)
                for k in ("success", "xy_error", "angle_error"):
                    m[k + str(cadence)] = np.mean([r[k] for r in rows])
            trace = read(path / key / "curve.json")
            assert (
                digest(path / key / "curve.json")
                == read(path / "finals.json")[key]["curve"]
            )
            for c in trace:
                curves.append(
                    dict(
                        **label,
                        **{
                            k: c[k]
                            for k in ["pct", "step", "block", "agent", "rank", "energy"]
                        },
                        H_agent=np.mean(c["encoder"][:2]),
                        H_block=np.mean(c["encoder"][2:4]),
                    )
                )
            for k in ["agent", "block", "rank"]:
                m["rho_quality_" + k] = spearmanr(
                    [-c["energy"] for c in trace[10:]], [c[k] for c in trace[10:]]
                ).statistic
            results.append(m)
        for key in read(path / "finals.json"):
            if key.endswith("_C") and method in ["C", "E", "SC"]:
                assert (
                    digest(path / key / "last.pt")
                    == read(path / "finals.json")[key]["sha"]
                )
    for mode, path in [("original", ROOT), ("stress", OUT / "stress")][
        : 1 if original_only else 2
    ]:
        for seed in SEEDS:
            from .train import reverse
            from experiments.pusht.design import classify

            trace = read(path / f"{seed}_parent/curve.json")
            for direction, transform in [("block", lambda x: x), ("agent", reverse)]:
                status = classify(transform(trace))
                row = dict(
                    mode=mode,
                    seed=seed,
                    factor=direction,
                    status=status,
                    at45=trace[-2][direction],
                    at50=trace[-1][direction],
                )
                for a in "AB":
                    t = read(path / f"{seed}_{a}/curve.json")
                    assert t[:11] == trace
                    row[a + "_final"] = t[-1][direction]
                    row[a + "_confirmed_after"] = (
                        recovery(transform(t)) if status == "selective_loss" else None
                    )
                states.append(row)
    tab = pd.DataFrame(results)
    planning = pd.DataFrame(plans)
    for name, rows in [
        ("endpoints", results),
        ("validation", curves),
        ("routes", scenes),
        ("actions", episodes),
        ("planner", plans),
        ("parents", states),
    ]:
        pd.DataFrame(rows).to_csv(dest / (name + ".csv"), index=False)
    tab.groupby("method").mean(numeric_only=True).drop(columns="seed").to_csv(
        dest / "means.csv"
    )
    contrasts = {}
    for treatment, control in [
        ("B", "A"),
        ("C", "A"),
        ("E", "A"),
        ("E", "B"),
        ("C", "E"),
        ("SB", "SA"),
        ("SC", "SA"),
    ]:
        if treatment not in methods or control not in methods:
            continue
        pairs = {}
        for a, b in [
            ("action", "preference"),
            ("action", "displacement_error"),
            ("action", "response"),
            ("fork", "assignment"),
            ("fork", "pusher_error"),
            ("fork", "cosine"),
        ]:
            pairs[a + "_" + b] = paired(
                *[
                    np.array([raw[m, s][a][b] for s in SEEDS])
                    for m in [treatment, control]
                ]
            )
        for cadence in [5, 25]:
            v = planning[planning.cadence == cadence]
            if treatment in set(v.method) and control in set(v.method):
                for metric in ["success", "xy_error", "angle_error"]:
                    pairs[metric + str(cadence)] = paired(
                        *[
                            v[v.method == m][metric]
                            .to_numpy(dtype=float)
                            .reshape(3, 50)
                            for m in [treatment, control]
                        ]
                    )
        contrasts[treatment + "-" + control] = pairs
    freeze(dest / "paired.json", contrasts)
    if not original_only:
        shutil.copyfile(ROOT / "environment.txt", dest / "environment.txt")
        planner_receipts = {}
        for prefix, src in [
            ("original25", ROOT / "review/planning.json"),
            ("original5", ROOT / "review/primitive5.json"),
            ("early5", OUT / "early/primitive5.json"),
        ]:
            for key, record in read(src).items():
                planner_receipts[prefix + "/" + key] = {
                    k: v for k, v in record.items() if k != "rows"
                }
        freeze(dest / "planner_receipts.json", planner_receipts)
        archive = []
        for key, row in read(ROOT / "review/metrics.json").items():
            end = read(ROOT / key / "curve.json")[-1]
            archive.append(
                dict(
                    seed=row["seed"],
                    path=row["arm"],
                    validation_block_r2=end["block"],
                    validation_pusher_r2=end["agent"],
                    phase_seconds=read(ROOT / key / "complete.json")["seconds"],
                    test_block_r2_observed=row["block"],
                    test_pusher_r2_observed=row["agent"],
                )
            )
        pd.DataFrame(archive).to_csv(dest / "observed_endpoints.csv", index=False)
        artifacts = [
            "design.json",
            "test_cuda.log",
            "robustness.csv",
            "early/finals.json",
            "stress/parents.json",
            "stress/finals.json",
            "diagnostics/original/inputs.json",
        ]
        for name in artifacts:
            shutil.copyfile(OUT / name, dest / name.replace("/", "_"))
        for name in ["metrics.csv", "results.json", "primitive5_deltas.json"]:
            shutil.copyfile(ROOT / "review" / name, dest / ("original_" + name))
        for name in ["parents.json", "finals.json", "freeze.json"]:
            shutil.copyfile(ROOT / name, dest / ("original_" + name))
        receipt = {}
        for mode, path in [
            ("original", ROOT),
            ("early", OUT / "early"),
            ("stress", OUT / "stress"),
        ]:
            for done in sorted(path.glob("307[234]_*/complete.json")):
                record = read(done)
                assert record["checkpoint"] == digest(done.parent / "last.pt")
                receipt[mode + "/" + done.parent.name] = record
        assert len(receipt) == 27
        freeze(dest / "receipts.json", receipt)
    print(
        tab.groupby("method")[
            [
                "Z_agent",
                "Z_block",
                "Z_agent_constant",
                "Z_agent_relative_error",
                "action_preference",
                "fork_assignment",
                "fork_relative_rmse",
                "success5",
            ]
        ]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--original-only", action="store_true")
    collate(p.parse_args().original_only)
