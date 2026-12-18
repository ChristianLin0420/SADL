from .identify import E, ROOT
from experiments.selective.screen import interval
from experiments.rank.report import bands
from scipy.stats import binomtest
import pandas as pd, numpy as np, json


def run():
    def tab(name):
        return pd.read_csv(E / (name + ".csv"))

    def display(d, name):
        d.to_csv(E / (name + ".csv"))
        print(name, d.round(6).to_string())

    p = tab("archive/policy")
    mean = p.groupby(["panel", "model", "method"]).mean(numeric_only=True)
    mean.to_csv(E / "means.csv")
    print(mean.loc["balanced", "C10"].round(5).to_string())
    print(
        mean.loc["balanced"]
        .reset_index()
        .query('method in ["whole","short"]')[
            ["model", "method", "regret", "success", "movement"]
        ]
    )
    metrics = {}
    for panel in ["balanced", "natural"]:

        def subset(m, method):
            return (
                p[(p.panel == panel) & (p.model == m) & (p.method == method)]
                .set_index("seed")
                .sort_index()
            )

        b, a, h, g, o = [
            subset(m, j)
            for m, j in [
                ("C10", "whole"),
                ("C10", "short"),
                ("H10", "whole"),
                ("H10", "short"),
                ("H1", "whole"),
            ]
        ]
        for k in ["regret", "success", "movement", "benefit"]:
            metrics[panel + " " + k] = a[k] - b[k]
        metrics[panel + " vs H10"] = a.regret - g.regret
        metrics[panel + " interaction"] = a.delta - g.delta
        metrics[panel + " vs H1"] = a.regret - o.regret
    paired = bands(metrics)
    display(paired, "paired")
    audit = []

    def add(name, x):
        audit.append(dict(name=name, **interval(x)))

    for (g, m), v in tab("logged").groupby(["group", "method"]):
        add(g + " " + m, v.delta)
    u = tab("updates")
    for m, z in u.groupby("model"):
        w = z.pivot(index="seed", columns="method", values="change")
        for l in w.columns:
            if l not in ("base", "base_equal"):
                add(m + " " + l, w[l] - w["base_equal" if l == "new_equal" else "base"])
    f = tab("archive/fixed").query("model=='C10'")
    for k in ["mae", "mismatch"]:
        w = f.pivot(index="seed", columns="target", values=k)
        add("fixed " + k, w.new - w.archive)
    for k in ["regret", "success", "movement", "benefit"]:
        w = p.query("panel=='balanced' and model=='C10'").pivot(
            index="seed", columns="method", values=k
        )
        for j in ["mix", "gauss", "point", "target_ref", "latent_ref", "physical_ref"]:
            add(k + " " + j, w[j] - w.whole)
    q = tab("archive/forecast").query("model=='C10'")
    for k in ["risk", "error", "contact", "free"]:
        z = q.pivot(index="seed", columns="head", values=k)
        add("forecast " + k, z.mix - z.gauss)
    aux = pd.DataFrame(audit).set_index("name")
    display(aux, "intervals")
    display(
        tab("logged").groupby(["group", "method"]).mean(numeric_only=True),
        "replay_means",
    )
    print(f.groupby("target").mean(numeric_only=True))
    print(q.groupby("head").mean(numeric_only=True))
    print(
        tab("archive/sizes")
        .query("model=='C10'")
        .groupby(["method", "k"])
        .mean(numeric_only=True)
    )
    print(
        tab("interventions").groupby(["method", "intervention"]).energy.mean().unstack()
    )
    print(
        tab("interventions")
        .groupby("seed")
        .first()[["relative256", "relative1024"]]
        .describe()
    )
    v = pd.concat(
        [
            tab(a)
            for a in [
                "scarce",
                "always",
                "none",
                "background",
                "slow",
                "gain",
                "sensor",
            ]
        ]
    )
    h = v.groupby(["case", "n", "method"]).mean(numeric_only=True)
    h.to_csv(E / "identification.csv")
    g = v[v.method == "quiet"].groupby(["case", "n"]).active.sum()
    print(g, [binomtest(int(j), 16).proportion_ci() for j in g[:2]])
    assert not json.loads((E / "gate.json").read_text())["train"]
    (E / "decision.json").write_text(
        json.dumps(
            dict(
                identification=True,
                update=False,
                fresh_training=0,
                visual=0,
                confirmation=0,
                heads=192,
                primary="C10 short",
                decision="stop",
                balanced=mean.loc[("balanced", "C10", "short")].to_dict(),
                natural=mean.loc[("natural", "C10", "short")]
                .fillna(0)
                .drop(["near", "far"])
                .to_dict(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
