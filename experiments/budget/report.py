"""Paired seed inference. No averaging across seeds until the contrast is formed."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from .common import E


def read(key):
    return pd.read_csv(E / (key + ".csv"))


def merge(key):
    prev, now = [read(k + "/" + key) for k in ("old", "new")]
    if key == "policy":
        prev.method = prev.method.replace(
            {"switch": "old_switch", "movement": "old_motion", "joint": "signed_cost"}
        )
        now = now[~now.method.isin(["physical", "whole", "filter"])]
    return pd.concat([prev, now], ignore_index=True)


def run():
    geometry = read("geometry")
    g = geometry.query('case=="scarce"')
    f = merge("forecast")
    p = merge("policy")
    d = merge("diagnostics")
    steps = read("steps")
    s = steps.query('method=="program"')
    t = read("transfer")
    labels = []
    values = []

    def row(table, m, value, model="C10", panel="balanced"):
        sub = table[table.method == m]
        if "model" in sub:
            sub = sub[sub.model == model]
        if "panel" in sub:
            sub = sub[sub.panel == panel]
        a = sub.set_index("seed").sort_index()
        assert list(a.index) == list(range(11200, 11216)), (m, value)
        return a[value].values

    def add(name, x):
        labels.append(name)
        values.append(x)

    add("proxy vs simple", row(g, "budget", "energy") - row(g, "simple", "energy"))
    for control in ["dense", "simple"]:
        for metric in ["obj", "effect"]:
            add(
                metric + " vs " + control,
                row(steps, "program", metric) - row(steps, control, metric),
            )
    for control in ["direct", "signed"]:
        for metric, table in [("contact", f), ("regret", p)]:
            add(
                metric + " reduction vs " + control,
                row(table, control, metric) - row(table, "paired", metric),
            )
    for control in ["scalar", "span", "shorted", "rescaled"]:
        add(
            control + " vs primary",
            row(t, control, "energy") - row(t, "primary", "energy"),
        )
    add(
        "energy vs equal leakage",
        row(g, "budget", "energy") - row(g, "matched", "energy"),
    )
    for metric in ["obj", "effect"]:
        add(
            metric + " equal length",
            row(steps, "matched_program", metric)
            - row(steps, "matched_simple", metric),
        )
    for control in [
        "signed_cost",
        "whole",
        "direct",
        "signed",
        "separate",
        "residual",
        "short",
    ]:
        for metric, sign in [
            ("success", 1),
            ("regret", -1),
            ("movement", -1),
            ("mirror", 1),
            ("expected", -1),
        ]:
            change = lambda m: sign * (
                row(p, "paired", metric, m) - row(p, control, metric, m)
            )
            add(metric + " gain over " + control, change("C10"))
            add(
                "C-H " + metric + " gain over " + control, change("C10") - change("H10")
            )
    for metric in ["regret", "success", "movement", "mirror"]:
        add(
            "natural delta " + metric,
            row(p, "paired", metric, panel="natural")
            - row(p, "whole", metric, panel="natural"),
        )
    for metric in ["error", "contrast", "contact"]:
        for control in ["signed", "residual", "separate", "direct"]:
            add(
                metric + " decrease vs " + control,
                row(f, control, metric) - row(f, "paired", metric),
            )
    for metric in ["same_goal_choice", "mirror_cos", "spearman"]:
        for control in ["signed", "joint", "separate"]:
            add(
                metric + " delta vs " + control,
                row(d, "paired", metric) - row(d, control, metric),
            )
    x = np.array(values).T
    draws = np.random.default_rng(70811).integers(16, size=(30000, 16))
    b = np.stack([np.bincount(i, minlength=16) for i in draws]) @ x / 16
    avg = x.mean(0)
    se = b.std(0, ddof=1)
    z = (b - avg) / se.clip(1e-15)
    crit = np.quantile(z[:, :9].max(1), 0.95)
    crit2 = np.quantile(abs(z).max(1), 0.95)
    lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
    out = pd.DataFrame(
        dict(
            name=labels,
            mean=avg,
            lo=lo,
            hi=hi,
            primary_lower=np.where(np.arange(len(avg)) < 9, avg - crit * se, np.nan),
            all_lo=avg - crit2 * se,
            all_hi=avg + crit2 * se,
        )
    )
    out.to_csv(E / "intervals.csv", index=False)
    pd.DataFrame(x, index=range(11200, 11216), columns=labels).to_csv(
        E / "paired.csv", index_label="seed"
    )
    print(out.iloc[:9].to_string(index=False))
    primary = g[g.method == "budget"]
    low = out.primary_lower
    decision = dict(
        geometry=bool(
            low[0] > 0
            and primary.energy.mean() >= 0.15
            and max(primary.state.mean(), primary.effect.mean()) <= 0.1
        ),
        encoder=bool(
            s.chosen.sum() >= 12
            and s.guard.max() <= 0.015
            and s.external.max() <= 0.03
            and (low[1:5] > 0).all()
        ),
        forecast=bool((low[5:9] > 0).all()),
        selected=int(s.chosen.sum()),
        guard=float(s.guard.max()),
        external=float(s.external.max()),
        zero=int((primary.energy.abs() < 1e-12).sum()),
        critical=crit,
        expanded=crit2,
        comparisons=len(avg),
    )
    decision["eligible"] = all(decision[k] for k in ["geometry", "encoder", "forecast"])
    (E / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)
    for tag, tbl, group in [
        ("forecast", f, ["model", "method"]),
        ("geometry", geometry, ["case", "method"]),
        ("policy", p, ["panel", "model", "method"]),
        ("diagnostics", d, ["panel", "model", "method"]),
        ("horizon", merge("horizon"), ["model", "method", "horizon"]),
        ("steps", steps, ["method"]),
        ("transfer", t, ["method"]),
    ]:
        tbl.drop(columns="seed").groupby(group).mean(numeric_only=True).to_csv(
            E / (tag + "_means.csv")
        )
    banks = pd.read_csv(E / "new/banks.csv.gz")
    new = banks[banks.method == "paired"]
    cal = []
    for model, T in new.groupby("model"):
        mx = T.groupby("seed").bound.max()
        for seed, v in T.groupby("seed"):
            margin = mx.drop(seed).max()
            switch = (v.primary_delta < -margin) & v.eligible
            for panel, r in v.groupby("panel"):
                flip = r.reference_flip
                cal.append(
                    dict(
                        seed=seed,
                        model=model,
                        panel=panel,
                        bound=mx[seed],
                        q90=margin,
                        covered=mx[seed] <= margin,
                        switch=switch.loc[r.index].mean(),
                        wrong=((r.physical_delta > 0) & switch.loc[r.index]).sum(),
                        two_margin_coverage=(r.bound <= 2 * r.margin).mean(),
                        flip=flip.mean(),
                        flip_n=flip.sum(),
                        mirror_if_flip=r.loc[flip, "mirror_expected"].mean(),
                        mirror_same=r.loc[~flip, "mirror_expected"].mean(),
                        mirror=r.mirror_expected.mean(),
                    )
                )
    pd.DataFrame(cal).to_csv(E / "calibration.csv", index=False)


if __name__ == "__main__":
    run()
