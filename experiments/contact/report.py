"""Seed-level estimates and paired simultaneous bootstrap bands."""

from pathlib import Path
import pandas as pd, numpy as np, json

E = Path("docs/mh_peira/conditional/contact/evidence")


def read(name):
    return pd.read_csv(E / (name + ".csv"))


def main():
    d = read("steps")
    r = read("risk")
    f = read("forecast")
    p = read("policy")
    c = pd.read_csv(E / "choices.csv.gz")
    diffs = {}
    for table, keys in {
        "forecast": ["model", "method"],
        "risk": ["case", "model"],
        "policy": ["panel", "model", "method"],
        "steps": ["mode", "method"],
        "budget": ["cap", "method"],
        "substitute": ["panel", "model", "method", "start"],
    }.items():
        read(table).groupby(keys).mean(numeric_only=True).drop(columns="seed").to_csv(
            E / (table + "_means.csv")
        )
    for case, q in r.groupby("case"):
        v = q.pivot(index="seed", columns="model", values="risk")
        for m in v:
            diffs[case + "." + m + "-full"] = v[m] - v.full
    for mode, t in d.groupby("mode"):
        for metric in ["obj", "risk", "arm"]:
            v = t.pivot(index="seed", columns="method", values=metric)
            for m in ["dense", "half", "augmented", "zero"]:
                diffs[mode + "." + metric + ".vs_" + m] = v.program - v[m]
            diffs[mode + "." + metric + ".equal"] = v.equal_program - v.equal_base
    for metric in ["error", "contact", "free", "nll"]:
        v = f.query("model=='C10'").pivot(index="seed", columns="method", values=metric)
        diffs["forecast." + metric] = v.weighted - v.direct
    for panel, t in p.groupby("panel"):
        for metric in ["regret", "success", "movement", "mirror", "expected"]:
            v = t.pivot(index="seed", columns=["model", "method"], values=metric)
            gap = lambda m: v["C10", m] - v["H10", m]
            k = panel + "." + metric + "."
            for m in ["whole", "direct", "uniform", "sampled", "short"]:
                diffs[k + m] = v["C10", "weighted"] - v["C10", m]
            diffs[k + "matched"] = gap("weighted")
            diffs[k + "interaction"] = gap("weighted") - gap("direct")
            diffs[k + "switch"] = v["C10", "switch"] - v["C10", "whole"]
    for cap, t in read("budget").groupby("cap"):
        for metric in ["obj", "risk"]:
            v = t.pivot(index="seed", columns="method", values=metric)
            diffs[cap + "." + metric] = v.spectral - v.simple
    for panel, t in (
        read("substitute").query("model=='C10' and start=='observed'").groupby("panel")
    ):
        for metric in ["error", "contact", "regret", "success", "movement"]:
            v = t.pivot(index="seed", columns="method", values=metric)
            diffs[panel + ".observed." + metric] = v.weighted - v.direct
    dif = pd.DataFrame(diffs)
    assert dif.shape[0] == 16 and dif.notna().all().all()
    dif.to_csv(E / "paired.csv")
    ix = np.random.default_rng(70811).integers(16, size=(30000, 16))
    draws = np.vstack([dif.values[j].mean(1) for j in np.array_split(ix, 30)])
    mean = dif.mean().values
    se = draws.std(0)
    q = np.quantile((abs(draws - mean) / se.clip(1e-13)).max(1), 0.95)
    a, b, l, u = np.quantile(draws, [0.025, 0.975, 0.05, 0.95], axis=0)
    res = pd.DataFrame(
        dict(
            mean=mean,
            lo=a,
            hi=b,
            lower=l,
            upper=u,
            family_lo=mean - q * se,
            family_hi=mean + q * se,
        ),
        index=dif.columns,
    )
    res.to_csv(E / "intervals.csv")
    print(
        res.loc[
            [
                "scarce.constant-full",
                "scarce.latent-full",
                "scarce.interaction-full",
                "adam.obj.vs_dense",
                "adam.risk.vs_dense",
                "adam.obj.equal",
                "adam.risk.equal",
                "forecast.error",
                "forecast.contact",
                "balanced.regret.direct",
                "balanced.regret.whole",
                "balanced.regret.interaction",
                "balanced.regret.matched",
                "balanced.success.direct",
                "balanced.movement.direct",
                "natural.regret.direct",
                "balanced.observed.regret",
                "calls.obj",
                "calls.risk",
            ]
        ].to_string()
    )
    print(read("budget").groupby(["cap", "method"]).mean(numeric_only=True))
    prog = d[(d["mode"] == "adam") & (d.method == "program")]
    target = json.loads((E / "target.json").read_text())["passed"]
    opt = bool(
        target
        and prog.chosen.sum() >= 12
        and prog.guard.max() <= 0.015
        and prog.independent.max() <= 0.03
        and all(
            res.loc[f"adam.{j}.vs_{k}", "lower"] > 0
            for j in ("risk", "obj")
            for k in ("half", "augmented", "dense", "zero")
        )
    )
    pred = bool(
        target
        and all(
            res.loc[k, "upper"] < 0
            for k in ("forecast.contact", "balanced.regret.direct")
        )
    )
    replay = bool(read("replay")[["weights", "readout"]].max().max() <= 1e-6)
    (E / "decision.json").write_text(
        json.dumps(
            dict(
                replay=replay,
                target=target,
                optimizer=opt,
                forecast=pred,
                eligible_for_joint=opt and pred and replay,
                selected=int(prog.chosen.sum()),
                max_guard=prog.guard.max(),
                max_external=prog.independent.max(),
                fallback=prog.loc[~prog.chosen, "seed"].tolist(),
                max_t=q,
            ),
            indent=2,
        )
        + "\n"
    )
    print((E / "decision.json").read_text())
    flip = []
    for (panel, model), t in c.groupby(["panel", "model"]):
        v = t.pivot(index=["seed", "task"], columns="method", values="success")
        for m in ["direct", "whole", "short"]:
            for s, h in v.groupby(level=0):
                flip.append(
                    dict(
                        panel=panel,
                        model=model,
                        control=m,
                        seed=s,
                        gain=(h.weighted & ~h[m]).sum(),
                        loss=(~h.weighted & h[m]).sum(),
                        both=(h.weighted & h[m]).sum(),
                    )
                )
    flip = pd.DataFrame(flip)
    flip.to_csv(E / "flips.csv", index=False)
    print(
        flip.query("model=='C10'").groupby(["panel", "control"]).sum(numeric_only=True)
    )


if __name__ == "__main__":
    main()
