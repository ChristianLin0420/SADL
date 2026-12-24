from pathlib import Path
import numpy as np
import pandas as pd

D = Path("docs/mh_peira/conditional/direction")
E = D / "evidence"


def read(f):
    return pd.read_csv(
        E / (f + ".csv" + (".gz" if f in ("choices", "controlled", "flows") else ""))
    )


def inference():
    data = read("choices")
    keys = ["bank", "panel", "seed", "task"]
    paired = data.set_index(keys + ["method"]).regret.unstack()
    rows = []
    for key, g in data.groupby(keys[:3] + ["method"]):
        bank, panel, s, method = key
        p = paired.loc[(bank, panel, s)]
        task = g.sort_values("task")
        diff = (p[method] - p.fixed_H1).to_numpy()
        common = (p.fixed_H1.gt(1e-8) & p.fixed_spectral.gt(1e-8)).to_numpy()
        rows.append(
            dict(
                bank=bank,
                panel=panel,
                seed=s,
                method=method,
                **task[
                    [
                        "regret",
                        "hit",
                        "expected",
                        "travel",
                        "harm",
                        "change",
                        "duplicate",
                        "available",
                        "avoidable",
                        "mirror",
                    ]
                ]
                .mean()
                .to_dict(),
                lost=((p.fixed_H1 + 1e-8 < p[method]) & p.fixed_H1.lt(1e-8)).mean(),
                harmH1=(diff > 1e-8).mean(),
                gainH1=(diff < -1e-8).mean(),
                shared_harm=(diff[common] > 1e-8).mean(),
                shared_gain=(diff[common] < -1e-8).mean(),
                shared_n=common.sum(),
                tail=np.sort(diff)[-5:].mean(),
                contact=task[task.gap < 0].regret.mean(),
                far=task[task.gap >= 0.25].regret.mean(),
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(E / "per_seed.csv", index=False)
    out.groupby(["bank", "panel", "method"]).mean().to_csv(E / "summary.csv")
    a = read("learning").query("step==800 and k==4").set_index(["seed", "method"])
    a = a[["obj", "arm"]].copy()
    for panel, tag in [("balanced", ""), ("natural", "natural_")]:
        b = out.query("bank=='pair' and panel==@panel").set_index(["seed", "method"])
        a = a.join(b[["regret", "travel", "hit", "expected"]].add_prefix(tag))
    comparisons = {}
    for key in a:
        m = a[key].unstack()
        for name in [
            "fixed_strict",
            "fixed_empirical",
            "fixed_raw",
            "fixed_spectral",
            "free_raw",
            "fixed_additive",
        ]:
            for other in ["fixed_H1", "fixed_spectral", "free_H1", "fixed_budget"]:
                if name != other:
                    comparisons["archive", key, name, other] = (
                        m[name] - m[other]
                    ).to_numpy()
    for fit in ("stochastic", "joint"):
        d = (
            read("decision")
            .query("fit==@fit")
            .pivot(index="seed", columns="method", values="excess")
        )
        for name in ["empirical", "raw", "strict", "budget"]:
            for other in ["H1", "spectral", "uniform", "budget"]:
                if name != other:
                    comparisons[fit, "excess", name, other] = (
                        d[name] - d[other]
                    ).to_numpy()
    X = np.stack(list(comparisons.values()), 1)
    mu = X.mean(0)
    se = X.std(0, ddof=1) / 4
    bootstrap = (
        np.random.default_rng(70811).multinomial(16, np.ones(16) / 16, 30000) @ X / 16
    )
    crit = np.quantile(np.abs(bootstrap - mu).__truediv__(se.clip(1e-12)).max(1), 0.95)
    result = pd.DataFrame(
        [
            (*key, m, s, m - crit * s, m + crit * s, crit)
            for key, m, s in zip(comparisons, mu, se)
        ],
        columns="panel metric method control delta se lower upper critical".split(),
    )
    result.to_csv(E / "intervals.csv", index=False)
    for f, keys in [
        ("decision", ["fit", "method"]),
        ("controlled", ["fit", "b", "method", "step"]),
        ("identification", ["anchor", "case", "n"]),
        ("learning", ["k", "step", "method"]),
        ("probe", ["bank", "panel", "method"]),
        ("calibration", ["n", "method"]),
    ]:
        read(f).drop(columns="seed").groupby(keys).mean(numeric_only=True).to_csv(
            E / (f + "_means.csv")
        )


if __name__ == "__main__":
    inference()
