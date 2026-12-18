"""Paired development evidence and decision. No confirmatory inference."""

import numpy as np
import pandas as pd
import json
from .screen import E


def bands(values):
    x = pd.DataFrame(values).to_numpy()
    n = len(x)
    assert np.isfinite(x).all()
    mu = x.mean(0)
    se = x.std(0, ddof=1) / np.sqrt(n)
    draws = np.random.default_rng(77645).multinomial(n, np.ones(n) / n, 30000) @ x / n
    z = np.abs(draws - mu) / np.where(se > 1e-12, se, 1.0)
    q = np.quantile(z.max(1), 0.95)
    return pd.DataFrame(
        dict(
            contrast=list(values),
            n=n,
            mean=mu,
            sd=se * np.sqrt(n),
            lo=np.quantile(draws, 0.025, 0),
            hi=np.quantile(draws, 0.975, 0),
            family_lo=mu - q * se,
            family_hi=mu + q * se,
        )
    )


def main():
    df = pd.read_csv(E / "scarce_11200_dev.csv")
    v = {m: g.set_index("seed").sort_index() for m, g in df.groupby("method")}
    a = df.groupby("method").mean(numeric_only=True)
    a.to_csv(E / "means.csv")
    c, h, ref = a.loc["CS"], a.loc["HS"], a.loc["H1"]
    tests = dict(
        object_size=c.obj >= ref.obj + 0.10,
        object_matched=c.obj > max(h.obj, a.loc["C00", "obj"]),
        arm=c.arm >= ref.arm - 0.05,
        geometry=c.geometry >= ref.geometry - 0.05,
        joint=c.joint >= ref.joint,
        guard=c.failed == 0,
        contact=c.hit < ref.hit,
        free=c.free <= ref.free + 0.02,
        goal=c.benefit > 0,
        regret_size=c.regret <= ref.regret - 0.020,
        matched=c.regret
        < min(
            h.regret,
            a.loc["C00", "regret"],
            a.loc["C10", "regret"],
            a.loc["H10", "regret"],
        ),
        success=c.success >= h.success,
        natural=c.natural <= h.natural + 0.005,
        movement=c.movement <= h.movement + 0.02,
    )
    decision = dict(
        development={k: bool(x) for k, x in tests.items()},
        passed=bool(all(tests.values())),
        calibration=0,
        confirmation=0,
        visual=0,
    )
    (E / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)
    assert not decision["passed"]
    diffs = {}
    for ref in ("H1", "HS", "C10", "CD", "C00", "CStop", "CHist", "CShift"):
        for k in (
            "regret",
            "obj",
            "arm",
            "geometry",
            "success",
            "movement",
            "natural",
            "paired",
            "cost",
            "credit",
            "raw",
            "hit",
            "free",
            "top8",
            "contact_regret",
        ):
            diffs[k + " CS-" + ref] = v["CS"][k] - v[ref][k]
    for k in ("regret", "obj", "arm", "success"):
        diffs[k + " interaction"] = diffs[k + " CS-HS"] - (v["C10"][k] - v["H10"][k])
        diffs[k + " C10-H10"] = v["C10"][k] - v["H10"][k]
    for m in ("CS", "HS", "CD", "HD"):
        diffs["switch " + m] = v[m].regret - v[m].raw
        diffs["blank " + m] = v[m].regret - v[m].blank
    bands(diffs).to_csv(E / "all_intervals.csv", index=False)
    keys = [
        "obj CS-H1",
        "obj CS-HS",
        "regret CS-H1",
        "regret CS-HS",
        "regret interaction",
        "regret CS-C10",
        "regret CS-CD",
        "success CS-HS",
        "switch CS",
    ]
    d = bands({k: diffs[k] for k in keys})
    d.to_csv(E / "contrasts.csv", index=False)
    print(d.round(5).to_string(index=False))
    curves = pd.read_csv(E / "scarce_11200_dev_curves.csv")
    prefix = curves[(curves.method == "H1") & (curves.step == 150)].set_index("seed")
    assert len(prefix) == 16
    subset = prefix.index[(prefix.obj < 0.7) & (prefix.arm >= 0.7)]
    traj = curves[curves.method == "H1"].pivot(
        index="seed", columns="step", values="obj"
    )
    acquire = traj[[0, 50, 100, 150]].max(1) >= 0.70
    subgroup = []
    for m, t in v.items():
        sub = t.loc[subset]
        subgroup.append(
            dict(
                method=m,
                low=len(sub),
                ever_readable=acquire.loc[subset].sum(),
                initial=prefix.loc[subset].obj.mean(),
                final=sub.obj.mean(),
                acquired=(sub.obj >= 0.7).sum(),
                joint=sub.joint.sum(),
                regret=sub.regret.mean(),
            )
        )
    pd.DataFrame(subgroup).to_csv(E / "prefix.csv", index=False)
    # Balance seeds on common arm readout ranges where possible. Descriptive only.
    if (E / "scarce_11200_loose.csv").exists():
        guard = pd.concat(
            [
                pd.read_csv(E / f"scarce_11200_{t}.csv").assign(eps=f)
                for t, f in [("tight", 0.0075), ("dev", 0.015), ("loose", 0.025)]
            ]
        )
        g = (
            guard[guard.method.isin(["HS", "CS"])]
            .groupby(["method", "eps"])
            .mean(numeric_only=True)
        )
        g.to_csv(E / "guard.csv")
        print(g[["arm", "obj", "regret", "failed"]])
        rows = []
        for seed, z in guard[guard.method.isin(["HS", "CS"])].groupby("seed"):
            t = {m: q.sort_values("arm") for m, q in z.groupby("method")}
            lower = max(y.arm.min() for y in t.values())
            upper = min(y.arm.max() for y in t.values())
            row = dict(seed=seed, lower=lower, upper=upper, overlap=lower <= upper)
            if lower <= upper:
                for k in ["obj", "regret"]:
                    row[k] = sum(
                        (1 if m == "CS" else -1)
                        * np.interp((lower + upper) / 2, y.arm, y[k])
                        for m, y in t.items()
                    )
            rows.append(row)
        pd.DataFrame(rows).to_csv(E / "matched_arm.csv", index=False)
    frames = []
    for p in sorted((E / "models").iterdir()):
        path = E / (p.name + ".csv")
        if path.exists():
            frames.append(pd.read_csv(path).assign(run=p.name))
    df = pd.concat(frames)
    tab = df.groupby(["run", "method"]).mean(numeric_only=True)
    tab.to_csv(E / "cohorts.csv")
    print(tab[["arm", "obj", "regret", "success", "failed"]].round(4).to_string())


if __name__ == "__main__":
    main()
