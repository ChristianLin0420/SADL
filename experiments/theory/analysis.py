from pathlib import Path
import numpy as np
import pandas as pd

D = Path("docs/mh_peira/conditional/theory")
E = D / "evidence"


def read(f):
    return pd.read_csv(E / (f + ".csv" + (".gz" if f in ("angles", "choices") else "")))


def inference():
    data = read("choices")
    keys = ["bank", "panel", "seed", "task"]
    paired = data.set_index(keys + ["method"]).regret.unstack()
    rows = []
    for key, g in data.groupby(keys[:3] + ["method"]):
        bank, panel, s, method = key
        p = paired.loc[(bank, panel, s)]
        task = g.sort_values("task")
        diff = (p[method] - p.CPA).to_numpy()
        common = (p.CPA.gt(1e-8) & p.H1.gt(1e-8)).to_numpy()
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
                lost=((p.CPA + 1e-8 < p[method]) & p.CPA.lt(1e-8)).mean(),
                harmCPA=(diff > 1e-8).mean(),
                gainCPA=(diff < -1e-8).mean(),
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
    a = read("learning").query("step==800").set_index(["seed", "method"])
    a = a[["obj", "arm"]].copy()
    for panel, tag in [("balanced", ""), ("natural", "natural_")]:
        b = out.query("bank=='pair' and panel==@panel").set_index(["seed", "method"])
        a = a.join(b[["regret", "travel", "hit", "expected"]].add_prefix(tag))
    controls = [k for k in a.index.levels[1] if k != "CPA+H"]
    mat = {}
    for key in a:
        m = a[key].unstack()
        for other in controls:
            mat[key, other] = (m["CPA+H"] - m[other]).to_numpy()
    X = np.stack(list(mat.values()), axis=1)
    rng = np.random.default_rng(70811)
    mean = X.mean(0)
    se = X.std(0, ddof=1) / 4
    boot = rng.multinomial(16, np.ones(16) / 16, 30000) @ X / 16
    mult = np.quantile(np.max(np.abs((boot - mean) / np.maximum(se, 1e-14)), 1), 0.95)
    table = pd.DataFrame(
        [
            dict(
                metric=k,
                control=b,
                estimate=m,
                lower=m - mult * v,
                upper=m + mult * v,
                se=v,
                critical=mult,
            )
            for (k, b), m, v in zip(mat, mean, se)
        ]
    )
    table.to_csv(E / "intervals.csv", index=False)
    for f, cols in [
        ("finite", ["p", "sigma", "n", "method"]),
        ("operator", ["case", "method"]),
        ("learning", ["step", "method"]),
        ("teacher", ["teacher", "n"]),
        ("bridge", ["ratio", "n", "step"]),
    ]:
        read(f).drop(columns="seed").groupby(cols).agg(["mean", "std"]).to_csv(
            E / (f + "_summary.csv")
        )
    print(
        table[table.control.isin(["CPA", "H1+H", "H1"])].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    inference()


def table():
    perf = (
        read("summary").query("panel=='balanced' and bank=='pair'").set_index("method")
    )
    learn = (
        read("learning").query("step==800").groupby("method").mean(numeric_only=True)
    )
    lines = []
    for (
        name
    ) in "SG SV SV+H H1 scalar CPA H1+H scalar+H CPA+H CPA+shuffle CPA+oracle inverse bilinear quadratic".split():
        t = perf.loc[name]
        u = learn.loc[name]
        lines.append(
            f"{name} & {u.obj:.4f} & {u.arm:.4f} & {t.regret:.5f} & {t.expected:.5f} & {100*t.hit:.2f} & {t.travel:.4f}"
            + r"\\"
        )
    (D / "table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    table()
