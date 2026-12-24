"""Descriptive paired inference from fixed cohorts. No training or selection."""

import json
import numpy as np
import pandas as pd
from scipy.stats import beta, norm
from .targets import ROOT as E
from .evaluate import decide


def save(records, name):
    df = pd.DataFrame(records)
    df.to_csv(E / (name + ".csv"), index=False)
    return df


def ci(v, alpha=0.05):
    x = np.asarray(v, float)
    assert np.isfinite(x).all()
    n = len(x)
    counts = bootstrap.setdefault(n, None)
    if counts is None:
        counts = np.random.default_rng(24680).multinomial(n, np.ones(n) / n, size=10000)
        bootstrap[n] = counts
    a, b = np.quantile((counts @ x) / n, [alpha / 2, 1 - alpha / 2])
    return dict(n=n, mean=x.mean(), lo=a, hi=b, level=1 - alpha)


bootstrap = {}


def read_frames():
    frames = []
    for p in sorted(E.glob("*_results.csv")):
        name = p.name[:-12]
        t = pd.read_csv(p)
        goals = pd.read_csv(E / (name + "_goals.csv.gz"))
        assert goals.groupby("seed").size().eq(96).all()
        for m, z in t.groupby("method"):
            u = goals.groupby("seed")
            np.testing.assert_allclose(
                u[m + "_regret"].mean(), z.sort_values("seed").regret, atol=1e-9
            )
            np.testing.assert_allclose(
                u[m + "_value"].mean(), z.sort_values("seed").value, atol=1e-9
            )
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def contrasts(df):
    records = []

    def add(q, label, terms):
        data = sum(q[m][k] * w for m, w in terms.items())
        records.append(dict(cohort=cohort, metric=k, label=label, **ci(data)))

    for cohort, frame in df.groupby("cohort"):
        q = {m: a.set_index("seed").sort_index() for m, a in frame.groupby("method")}
        for k in (
            "arm",
            "obj",
            "obj256",
            "geometry",
            "joint",
            "hit",
            "free",
            "contrast",
            "pred5",
            "regret",
            "value",
            "target_regret",
            "armcost",
            "success",
            "contact_regret",
            "near",
            "far",
            "fail",
        ):
            if frame[k].isna().any():
                continue
            if "FrozenUse" in q:
                add(q, "frozen use", {"FrozenUse": 1, "Frozen": -1})
                continue
            for m in q:
                if m != "C11":
                    add(q, "C11 minus " + m, {"C11": 1, m: -1})
            if cohort in ("time", "clock"):
                continue
            for t in ("C", "H"):
                for x, y, label in [
                    ("10", "00", "retention"),
                    ("01", "00", "use"),
                    ("11", "10", "use after retention"),
                    ("11", "01", "retention after use"),
                ]:
                    add(q, t + " " + label, {t + x: 1, t + y: -1})
                add(
                    q,
                    t + " interaction",
                    {t + "11": 1, t + "00": 1, t + "10": -1, t + "01": -1},
                )
            add(q, "CPA without terms", {"C00": 1, "H00": -1})
            add(q, "CPA differential", {"C11": 1, "H11": -1, "C00": -1, "H00": 1})
    return save(records, "paired")


def assignments():
    rows = []
    for tag in ["scarce_11000_grid", "scarce_11100_cal", "joint_40_recovery"]:
        f = E / (tag + "_goals.csv.gz")
        if not f.exists():
            continue
        g = pd.read_csv(f)
        cohort = tag.split("_")[-1]
        for m in ["H1", "C00", "C10", "C11", "H11", "C01", "H00"]:
            # Across both goals the best achievable distance is common between methods.
            # The paired benefit is stored, recompute both goal distances for a sensitivity analysis.
            for s, t in g.groupby("seed"):
                rows.append(
                    dict(
                        seed=s,
                        phase=cohort,
                        method=m,
                        benefit=t[m + "_value"].mean(),
                        regret=t[m + "_regret"].mean(),
                        change=(t[m + "_id"] != t[m + "_opp"]).mean(),
                        ties=t.tie.mean(),
                    )
                )
    save(rows, "goal_sensitivity")


def main():
    df = read_frames()
    df["cohort"] = np.where(
        df.phase == "stress", df["case"], df.phase.replace({"control": "cal"})
    )
    assert not df.duplicated(["seed", "cohort", "method"]).any()
    sizes = df.groupby(["cohort", "method"]).size()
    means = df.groupby(["cohort", "method"]).mean(numeric_only=True)
    means["n"] = sizes
    means["bad"] = (means.fail * means.n).round().astype(int)
    means["upper"] = np.where(
        means.bad == means.n, 1, beta.ppf(0.95, means.bad + 1, means.n - means.bad)
    )
    means.to_csv(E / "means.csv")
    df[df.fail == 1].to_csv(E / "failures.csv", index=False)
    pairs = contrasts(df)
    failures = {}
    for cohort in ("grid", "cal"):
        criteria = decide(df[df.cohort == cohort])
        failures[cohort] = bool(criteria.eligible.any())
    evidence = []
    for case in ("joint", "scarce"):
        f = pd.read_csv(E / f"paths_{case}.csv")
        for (m, metric), a in f.groupby(["method", "metric"]):
            p = a.pivot(index="seed", columns="stage", values="regret")
            for name in p:
                evidence.append(
                    dict(case=case, method=m, metric=metric, stage=name, **ci(p[name]))
                )
            for x, y in [
                ("expected_code", "trained"),
                ("expected_cost", "expected_code"),
                ("physical_expected", "expected_cost"),
                ("realized", "trained"),
            ]:
                evidence.append(
                    dict(
                        case=case,
                        method=m,
                        metric=metric,
                        stage=x + " - " + y,
                        **ci(p[x] - p[y]),
                    )
                )
    save(evidence, "references")
    signals = []
    for f in sorted(E.glob("*_1????.csv")) + [E / "joint_40.csv"]:
        t = pd.read_csv(f)
        for k in ["full", "single", "shifted", "overlap", "lam", "cutoff"]:
            signals.append(
                dict(
                    source=f.stem,
                    metric=k,
                    active=t.active.sum(),
                    **ci((t[k + "0"] + t[k + "1"]) * 0.5),
                )
            )
    save(signals, "signals")
    assignments()
    q = df[df.cohort == "cal"]
    r = q.pivot(index="seed", columns="method", values="regret")
    o = q.pivot(index="seed", columns="method", values="obj")
    sd = max((r.C11 - r.H1).std() / 0.02, (o.C11 - o.H1).std() / 0.1)
    nominal = int(np.ceil((sd * (norm.ppf(1 - 0.025 / 18) + norm.ppf(0.8))) ** 2))
    decision = dict(
        eligible=failures,
        nominal_seeds_for_H1_only=nominal,
        minimum=128,
        ceiling=256,
        fresh_confirmation_runs=0,
        visual_runs=0,
        decision="stop",
        evaluated=len(df),
        by_cohort=df.cohort.value_counts().to_dict(),
    )
    (E / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)
    print(
        pairs.query(
            "cohort=='cal' and label in ['C11 minus H1','C11 minus H11','C use after retention','C retention','C11 minus C00'] and metric in ['regret','obj','hit','value','armcost']"
        )
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
