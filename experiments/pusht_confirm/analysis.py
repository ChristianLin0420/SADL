"""Archive run-level evidence, seed comparisons, and separate task uncertainty."""

import json
from pathlib import Path
import shutil
import numpy as np
from .device import owner
import pandas as pd
import torch
from experiments.pusht.design import validate_rows
from experiments.pusht_replication.analysis import events, episode_interval, summarize
from .design import OUT, KEYS, read, digest
from .rules import CONTRASTS, METRICS, decide, delta, direction

DEST = Path("docs/mh_peira/gate2a4")


def save(name, data):
    (DEST / (name + ".json")).write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def csv(name, data):
    pd.DataFrame(data).to_csv(DEST / (name + ".csv"), index=False)


def training():
    finals = read(OUT / "finals.json")
    receipts, curves, hist, grads, doses = {}, [], [], [], []
    for key in KEYS:
        d = OUT / key
        arm = key[-1]
        label = dict(seed=int(key[:4]), arm=arm)
        r = receipts[key] = read(d / "complete.json")
        f = finals[key]
        assert digest(d / "last.pt") == r["checkpoint"] == f["sha"]
        assert (
            r["gpu"]["physical_gpu"] == owner(int(key[:4]))
            and digest(d / "curve.json") == f["curve"]
        )
        assert digest(d / "exports/pusht/weights_epoch_1.pt") == f["weights"]
        trace = read(d / "curve.json")
        assert [v["pct"] for v in trace] == list(range(0, 101, 5))
        for v in trace:
            curves.append(
                dict(
                    **label,
                    **{
                        k: v[k]
                        for k in ("pct", "step", "rank", "energy", "agent", "block")
                    },
                    H_agent=np.mean(v["encoder"][:2]),
                    H_block=np.mean(v["encoder"][2:4]),
                    H_orientation=np.mean(v["encoder"][4:]),
                    orientation=np.mean(v["projected"][4:]),
                )
            )
        for k in ("agent", "block"):
            hist.append(dict(**label, **events(trace, k)))
        logs = torch.load(d / "last.pt", map_location="cpu", weights_only=False)["logs"]
        assert [r["step"] for r in logs] == list(range(1, 5018))

        def alpha(row):
            return row.get("alpha", 0.003 if "energy" in row else 0.0)

        doses.append(
            dict(
                **label,
                active=sum(alpha(v) > 0 for v in logs),
                nominal=sum(alpha(v) for v in logs) / 0.003,
                lr_weighted=sum(alpha(v) * v["lr"] for v in logs),
                clip=np.mean([v["norm"] > 1 for v in logs]),
                jitter=sum(v.get("jitter_h1", 0) > 0 for v in logs),
            )
        )
        for v in logs:
            if "aux_grad" in v:
                grads.append(
                    dict(
                        **label,
                        alpha=alpha(v),
                        lr=v["lr"],
                        **{
                            k: v[k]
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
    save("training", receipts)
    for k, data in [
        ("curves", curves),
        ("events", hist),
        ("gradients", grads),
        ("exposure", doses),
    ]:
        csv(k, data)


def collect():
    measurements, plans, part = [
        read(OUT / (k + ".json")) for k in ("measurements", "plans", "partition")
    ]
    tables = {
        k: [] for k in ("routes", "sensitivity", "actions", "planner", "endpoints")
    }
    planning = {}
    tasks = {}
    for key in KEYS:
        d = OUT / key
        arm = key[-1]
        label = dict(seed=int(key[:4]), arm=arm)
        assert measurements[key] == digest(d / "metrics.json") and plans[key] == digest(
            d / "planning.json"
        )
        m, p = read(d / "metrics.json"), read(d / "planning.json")
        validate_rows(p["rows"], part["planning"])
        assert (
            p["gpu"]["physical_gpu"] == owner(int(key[:4]))
            and p["config"]["receding_horizon"] == 1
            and len(p["rows"]) == 50
        )
        planning[key] = {k: v for k, v in p.items() if k != "rows"}
        for k, records in [
            ("routes", m["routes"]),
            ("sensitivity", m["sensitivity"]),
            ("planner", p["rows"]),
        ]:
            tables[k].extend(dict(**label, **v) for v in records)
        row = dict(**label, **m["scores"])
        for name, n in [("action", 148), ("fork", 128)]:
            data = m[name]
            assert data["episode"] == part["clips"][:n]
            tables["actions"].extend(
                pd.DataFrame(data).assign(**label, test=name).to_dict("records")
            )
            for k, vals in data.items():
                if "episode" not in k:
                    metric = name + "_" + k
                    row[metric] = np.mean(np.asarray(vals, float))
                    tasks.setdefault((arm, metric), []).append(vals)
        row["fork_rmse"] = (
            np.sqrt(row["fork_differential_sq"] / row["fork_null_sq"])
            if row["fork_null_sq"] > 0
            else np.nan
        )
        for k in ("success", "xy_error", "angle_error"):
            vals = [v[k] for v in p["rows"]]
            row[k] = np.mean(vals)
            tasks.setdefault((arm, k), []).append(vals)
        tables["endpoints"].append(row)
    for k, rows in tables.items():
        csv(k, rows)
    save("planning", planning)
    return pd.DataFrame(tables["endpoints"]), tasks


def contrast(t, tasks):
    estimates, paired, conditional = [], [], []
    omitted = []
    for c in CONTRASTS:
        for m in METRICS:
            values = delta(t, c, m)
            if not np.isfinite(values).all():
                assert "_rho_" in m or m == "fork_rmse"
                omitted.append(
                    dict(
                        contrast=c,
                        metric=m,
                        undefined=values.index[~np.isfinite(values)].tolist(),
                    )
                )
                continue
            estimates.append(dict(contrast=c, metric=m, **summarize(values.values)))
            paired.extend(
                dict(
                    contrast=c,
                    metric=m,
                    seed=s,
                    effect=v,
                    leave_out=(values.sum() - v) / 9,
                )
                for s, v in values.items()
            )
            if (c[0], m) in tasks:
                diff = np.array(tasks[c[0], m], float) - np.array(tasks[c[1], m], float)
                conditional.append(
                    dict(contrast=c, metric=m, **episode_interval(direction(m) * diff))
                )
    save("undefined", omitted)
    csv("comparisons", estimates)
    csv("paired_seeds", paired)
    csv("conditional", conditional)
    save("decision", decide(t, pd.read_csv(DEST / "balance.csv")))
    t.groupby("arm").mean(numeric_only=True).drop(columns="seed").to_csv(
        DEST / "means.csv"
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for n in [
        "partition",
        "poses",
        "development",
        "freeze",
        "finals",
        "ridges",
        "eval_freeze",
        "measurements",
        "plans",
    ]:
        shutil.copyfile(OUT / (n + ".json"), DEST / (n + ".json"))
    for n in ["dev.log", "balance.csv", "histograms.csv", "support.csv"]:
        shutil.copyfile(OUT / n, DEST / n)
    training()
    contrast(*collect())


if __name__ == "__main__":
    main()
