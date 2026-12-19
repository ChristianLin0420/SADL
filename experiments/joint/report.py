"""All comparisons use paired training-seed means, including fallbacks."""

from pathlib import Path
import numpy as np, pandas as pd, json

E = Path("docs/mh_peira/conditional/joint/evidence")


def read(k):
    return pd.read_csv(E / (k + ".csv"))


def main():
    r = read("geometry").query("case=='scarce'")
    step = read("steps")
    f = read("forecast").query("model=='C10'")
    policy = read("policy")
    c = pd.read_csv(E / "choices.csv.gz")
    assert c.groupby(["seed", "panel", "model", "method"]).size().eq(96).all()
    dif = {}
    for m, x in [("deletion", "ordinary"), ("arm", "shift")]:
        v = r.pivot(index="seed", columns="method", values=m)
        dif[m] = (v[x] - v.joint) * (1 if m == "deletion" else -1)
    for metric in ["state", "effect", "obj", "arm"]:
        v = step.pivot(index="seed", columns="method", values=metric)
        for k in ["dense", "simple", "historical"]:
            dif[metric + "." + k] = v.program - v[k]
        dif[metric + ".matched"] = v.matched_program - v.matched_simple
        for k in ("none", "ordinary"):
            q = read(k + "_steps").query("method=='program'").set_index("seed")
            dif[metric + "." + k] = v.program - q[metric]
    for m in ["error", "contact", "nll", "free"]:
        v = f.pivot(index="seed", columns="method", values=m)
        dif["forecast." + m] = v.signed - v.direct
    for panel, d in policy.groupby("panel"):
        for metric in [
            "regret",
            "expected",
            "movement",
            "success",
            "mirror",
            "touch",
            "near",
            "far",
        ]:
            v = d.pivot(index="seed", columns=["model", "method"], values=metric)
            gap = lambda k: v["C10", k] - v["H10", k]
            prefix = panel + "." + metric + "."
            for a, b in [
                ("joint", "direct"),
                ("joint", "whole"),
                ("joint", "signed"),
                ("joint", "direct_cost"),
                ("signed", "direct"),
                ("short", "whole"),
                ("movement", "whole"),
                ("weighted", "direct"),
            ]:
                dif[prefix + a + "-" + b] = v["C10", a] - v["C10", b]
            dif[prefix + "matched"] = gap("joint")
            dif[prefix + "interaction"] = gap("joint") - gap("direct")
    for key in [
        "geometry",
        "capacity",
        "alignment",
        "steps",
        "forecast",
        "policy",
        "diagnostics",
        "horizon",
        "ordinary_steps",
        "none_steps",
        "stability",
    ]:
        table = read(key)
        cols = [
            j
            for j in ["width", "case", "panel", "model", "method", "horizon", "removed"]
            if j in table
        ]
        table.groupby(cols).mean(numeric_only=True).drop(columns="seed").to_csv(
            E / (key + "_means.csv")
        )
    # The full reported family also includes exploratory diagnostics.
    df = pd.DataFrame(dif)
    assert df.notna().all().all() and list(df.index) == list(range(11200, 11216))
    df.to_csv(E / "paired.csv")
    index = np.random.default_rng(70811).integers(16, size=(30000, 16))
    draw = np.vstack([df.values[x].mean(1) for x in np.array_split(index, 30)])
    mean = df.mean().values
    se = draw.std(0)
    q = np.quantile((np.abs(draw - mean) / se.clip(1e-14)).max(1), 0.95)
    a, b, l, u = np.quantile(draw, [0.025, 0.975, 0.05, 0.95], axis=0)
    z = pd.DataFrame(
        dict(
            mean=mean,
            lo=a,
            hi=b,
            low=l,
            high=u,
            family_lo=mean - q * se,
            family_hi=mean + q * se,
        ),
        index=df.columns,
    )
    z.to_csv(E / "intervals.csv")
    geom = bool((z.loc[["deletion", "arm"], "low"] > 0).all())
    pg = step.query("method=='program'")
    opt = bool(
        pg.chosen.sum() >= 12
        and pg.guard.max() <= 0.015
        and pg.external.max() <= 0.03
        and all(
            z.loc[j + "." + k, "low"] > 0
            for j in ["obj", "effect"]
            for k in ["dense", "simple"]
        )
    )
    pred = bool(
        z.loc["forecast.contact", "high"] < 0
        and z.loc["balanced.regret.joint-direct", "high"] < 0
    )
    decision = dict(
        geometry=geom,
        optimizer=opt,
        forecast=pred,
        eligible=geom and opt and pred,
        selected=int(pg.chosen.sum()),
        fallback=pg.loc[~pg.chosen, "seed"].tolist(),
        guard=pg.guard.max(),
        external=pg.external.max(),
        contrasts=len(z),
        critical=q,
    )
    (E / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)
    flips = []
    for (panel, m, s), d in c.groupby(["panel", "model", "seed"]):
        a = d.pivot(index="task", columns="method", values="success")
        for candidate, base in [
            ("joint", "direct"),
            ("joint", "whole"),
            ("joint", "signed"),
            ("short", "whole"),
            ("signed", "direct"),
        ]:
            flips.append(
                dict(
                    panel=panel,
                    model=m,
                    seed=s,
                    method=candidate,
                    base=base,
                    won=(a[candidate] & ~a[base]).sum(),
                    lost=(~a[candidate] & a[base]).sum(),
                    both=(a[candidate] & a[base]).sum(),
                )
            )
    g = pd.DataFrame(flips)
    g.to_csv(E / "flips.csv", index=False)
    print(
        g.query("model=='C10' and panel=='balanced'")
        .groupby(["method", "base"])[["won", "lost", "both"]]
        .sum()
    )
    print(
        z.loc[
            [
                "arm",
                "deletion",
                "obj.dense",
                "effect.dense",
                "obj.simple",
                "effect.simple",
                "obj.matched",
                "obj.ordinary",
                "obj.none",
                "forecast.contact",
                "forecast.error",
                "balanced.regret.joint-direct",
                "balanced.regret.joint-signed",
                "balanced.regret.signed-direct",
                "balanced.regret.matched",
                "balanced.regret.interaction",
                "balanced.regret.short-whole",
                "natural.regret.joint-direct",
                "balanced.movement.joint-whole",
            ]
        ].to_string()
    )


if __name__ == "__main__":
    main()
