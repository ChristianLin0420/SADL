"""Evaluate the fixed contract. Keep all goals paired within training seeds."""

import json
import pandas as pd
import numpy as np
from scipy.stats import beta
from .eval import ROOT as E


def load(path):
    return json.loads(path.read_text())


def scores(x, alpha=0.05):
    x = np.asarray(x, float)
    assert np.isfinite(x).all()
    n = len(x)
    if n not in samples:
        samples[n] = np.random.default_rng(24680).integers(n, size=(10000, n))
    low, high = np.quantile(x[samples[n]].mean(1), [alpha / 2, 1 - alpha / 2])
    return dict(n=n, mean=x.mean(), lo=low, hi=high, level=1 - alpha)


samples = {}


def save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(E / (name + ".csv"), index=False)
    return df


def path_check():
    d = pd.DataFrame(load(E / "localization.json")["records"])
    keys = ["method", "case", "stage", "h", "group"]
    save(
        [
            {**dict(zip(keys, k)), "metric": m, **scores(g[m])}
            for k, g in d.groupby(keys)
            for m in ("gain", "error", "contact_ap", "prevalence")
        ],
        "path",
    )
    rows = []
    for case, r in load(E / "discovery.json").items():
        y = pd.DataFrame(r)
        rows.append(
            dict(
                case=case,
                **scores(y.agreement),
                null95=np.quantile(np.mean(y.null.tolist(), 0), 0.95),
                top=y.top.mean(),
                shifted_top=np.mean(y.null_top.tolist()),
                minimum=y.bottom.mean(),
            )
        )
    save(rows, "overlap")


def main():
    policy = load(E.parent / "policy.json")
    n = policy["n"]
    seeds = list(range(9400, 9400 + n))
    controls = policy["controls"]
    sets = "scarce joint easy random3 background variable none".split()
    p = []
    matched = []
    averages = []
    fails = []
    reliability = []
    goals = []
    factorial = []
    rules = {}
    criteria = []

    def check(name, value):
        rules[name] = bool(value)

    for case in sets:
        raw = E / "raw" / "confirm" / case
        rec = load(raw / "receipt.json")
        methods = rec["methods"]
        assert rec["device"]["physical_gpu"] == 0 and rec["seeds"] == seeds
        assert len(methods) == (14 if case == "scarce" else 5)
        t = pd.read_csv(E / f"confirm_{case}.csv")
        b = pd.read_csv(E / f"confirm_{case}_goals.csv.gz")
        assert b.groupby("seed").size().eq(96).all() and b.bank.nunique() == n
        assert not b.duplicated(["seed", "goal"]).any()
        assert t.groupby("method").size().eq(n).all()
        g = {m: t[t.method == m].set_index("seed").sort_index() for m in methods}
        for m, d in g.items():
            assert (
                d.index.tolist() == seeds
                and d[["obj", "arm", "geometry", "pred5", "regret", "free", "held"]]
                .notna()
                .all()
                .all()
            )
            assert load(raw / (m + ".json"))["start"] == rec["initial"]
            np.testing.assert_allclose(
                b.groupby("seed")[m + "_regret"].mean(), d.regret, atol=1e-8
            )
            bad = (d.held > 0.03) | (d.stalled == 1)
            count = int(bad.sum())
            up = beta.ppf(0.95, count + 1, n - count) if count < n else 1.0
            reliability.append(
                dict(
                    case=case,
                    method=m,
                    bad=count,
                    bound=up,
                    held=int((d.held > 0.03).sum()),
                    stall=int(d.stalled.sum()),
                )
            )
            if m == "RC" and case == "scarce":
                check("reliability", up < 0.05)
            for seed, row in d[bad].iterrows():
                fails.append(
                    dict(
                        case=case,
                        method=m,
                        seed=seed,
                        held=row.held,
                        stalled=row.stalled,
                    )
                )
            averages.append(
                dict(case=case, method=m, **d.mean(numeric_only=True).to_dict())
            )
            for group, y in [("all", b), *b.groupby("stratum")]:
                diff = y.worst - y.best
                available = y.random - y.best
                chosen = y[m + "_regret"]
                goals.append(
                    dict(
                        case=case,
                        method=m,
                        group=group,
                        n=len(y),
                        regret=chosen.mean(),
                        oracle=y.best.mean(),
                        q10=available.quantile(0.1),
                        q50=available.median(),
                        q90=available.quantile(0.9),
                        ties=(diff < 1e-8).mean(),
                        coverage=(y.best <= 0.2).mean(),
                        success=((chosen + y.best) <= 0.2).mean(),
                        disagreement=(y[m + "_id"] != y["H1_id"]).mean(),
                        arm=y[m + "_arm"].mean(),
                        random=available.mean(),
                        probe=y[m + "_probe"].mean(),
                        unique=y.unique_starts.mean(),
                    )
                )
        metrics = "obj arm geometry joint pred5 free regret success armcost probe early near far rank".split()
        if case != "none":
            metrics += ["hit", "contrast"]
        if case == "scarce":
            metrics += ["obj12", "obj64", "obj256"]
        for metric in metrics:
            for method in methods:
                if method == "RC":
                    continue
                delta = g["RC"][metric] - g[method][metric]
                p.append(dict(case=case, method=method, metric=metric, **scores(delta)))
                if case != "scarce":
                    if (
                        case in ("joint", "easy")
                        and method == "H1"
                        and metric == "joint"
                    ):
                        check(case, delta.mean() >= -0.05)
                    continue
                alpha = None
                if metric in ["regret", "hit"] and method in controls:
                    alpha = 0.05 / 18
                if metric == "obj" and method in "H1 KeepH KeepC RH Hist".split():
                    alpha = 0.01
                if method == "H1" and metric in ("arm", "geometry", "free"):
                    alpha = 0.10
                if alpha is not None:
                    res = scores(delta, alpha)
                    criteria.append(dict(method=method, metric=metric, **res))
                    test = (
                        res["hi"] < 0
                        if metric in ["hit", "regret"]
                        else res["hi"] < 0.02
                        if metric == "free"
                        else res["lo"] > -0.05
                        if metric in ("arm", "geometry")
                        else res["lo"] > 0
                    )
                    check(method + "_" + metric, test)
                if method == "H1":
                    if metric == "joint":
                        check("joint3", delta.mean() >= 0)
                    if metric == "obj":
                        check("object_size", delta.mean() >= 0.10)
                    if metric == "regret":
                        check("regret_size", delta.mean() <= -0.02)
                    if metric in ["pred5", "obj12", "obj64", "obj256"]:
                        check(metric, delta.mean() > 0)
            effects = {
                "CPA without reward": ("KeepC", "KeepH"),
                "CPA with reward": ("RC", "RH"),
                "reward on H1": ("RH", "KeepH"),
                "reward on CPA": ("RC", "KeepC"),
            }
            if case == "scarce":
                effects.update(
                    {
                        "head on H1": ("HeadH", "KeepH"),
                        "head on CPA": ("HeadC", "KeepC"),
                    }
                )
            deltas = {k: g[a][metric] - g[b][metric] for k, (a, b) in effects.items()}
            deltas["interaction"] = deltas["reward on CPA"] - deltas["reward on H1"]
            for k, v in deltas.items():
                factorial.append(dict(case=case, metric=metric, effect=k, **scores(v)))
        if case == "scarce":
            policies = {
                m: sum(g[k][["arm", "obj", "regret"]] * w for k, w in values.items())
                for m, values in policy["matched"].items()
            }
            for m, d in policies.items():
                gap = (policies["RC"].arm - d.arm).mean()
                result = scores(policies["RC"].obj - d.obj, 0.005)
                matched.append(
                    dict(method=m, arm_gap=gap, **d.mean().to_dict(), **result)
                )
                if m != "RC":
                    check("matched_" + m, abs(gap) <= 0.01 and result["lo"] > 0)
    for rows, name in [
        (p, "paired"),
        (criteria, "contract"),
        (averages, "means"),
        (fails, "failures"),
        (reliability, "reliability"),
        (goals, "banks"),
        (factorial, "factorial"),
        (matched, "matched"),
    ]:
        save(rows, name)
    decision = dict(
        n=n, runs=len(averages) * n, passed=all(rules.values()), rules=rules
    )
    (E / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)


if __name__ == "__main__":
    path_check()
    main()
