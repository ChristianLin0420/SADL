"""Reporting and paired seed contrasts. No selection on physical metrics."""

import numpy as np, pandas as pd, json
from .screen import E, OLD, interval
from experiments.rank.report import bands


def read(name):
    return pd.read_csv(E / (name + ".csv"), dtype={"policy": str})


def main():
    threshold = json.loads((E / "threshold.json").read_text())["threshold"]
    p = read("policy")
    log = read("logged")
    d = log[log.split == "audit"]
    agg = p.groupby(["panel", "model", "policy"]).mean(numeric_only=True)
    agg.to_csv(E / "panel_means.csv")
    contrasts = {}
    decision = {}
    for panel in ["balanced", "natural", "archive"]:
        temp = p[p.panel == panel]

        def subset(m, rule):
            return (
                temp[(temp.model == m) & (temp.policy == rule)]
                .set_index("seed")
                .sort_index()
            )

        orig = subset("C10", "whole")
        new = subset("C10", threshold)
        base = subset("H10", "whole")
        comp = subset("H10", threshold)
        for label, x in [
            ("within", new.regret - orig.regret),
            ("movement", new.movement - orig.movement),
            ("success", new.success - orig.success),
            ("baseline", orig.regret - base.regret),
            ("deployed", new.regret - comp.regret),
            ("interaction", new.change - comp.change),
        ]:
            contrasts[panel + " " + label] = x
        decision[panel] = dict(
            regret=float(new.regret.mean()),
            reference=float(orig.regret.mean()),
            delta=float(new.change.mean()),
            success=float(new.success.mean()),
            movement=float((new.movement - orig.movement).mean()),
            gains=int(new.gain.sum()),
            losses=int(new.loss.sum()),
        )
        assert np.allclose(new.change, new.regret - orig.regret)
    picks = [
        "balanced within",
        "balanced success",
        "balanced movement",
        "balanced baseline",
        "balanced deployed",
        "balanced interaction",
        "natural within",
    ]
    stats = bands({k: contrasts[k] for k in picks})
    stats.to_csv(E / "paired.csv", index=False)
    print(stats.round(6).to_string(index=False))
    bands(contrasts).to_csv(E / "panel_intervals.csv", index=False)
    rr = []
    for (m, t), z in d.groupby(["model", "policy"]):
        rr.append(
            dict(
                model=m,
                policy=t,
                **interval(z.difference),
                seed_se=z.difference.sem(),
                episode_se=np.linalg.norm(z.se) / len(z),
                match=z.matches.sum(),
                changed_match=z.changed_matches.sum(),
                over=z.changes.sum() / z.n.sum(),
                worst=z.maximum.max(),
                tail=z["tail"].mean(),
                plugin=z.plugin.mean()
            )
        )
    g = pd.DataFrame(rr)
    g.to_csv(E / "log_summary.csv", index=False)
    print(g[g.policy == threshold].round(6).to_string(index=False))
    bridge = read("bridge")
    items = []
    for group, z in bridge[bridge.model == "C10"].groupby("group"):
        for k in (
            "projected",
            "estimate",
            "physical",
            "axes",
            "noarm",
            "arm_fixed",
            "nobackground",
            "move",
            "component",
        ):
            items.append(dict(group=group, label=k, **interval(z[k])))
        items.append(
            dict(
                group=group,
                label="DR minus simulated",
                **interval(z.estimate - z.projected)
            )
        )
    match = read("matched")
    for name, z in match.groupby("method"):
        items.append(dict(group="matched", label=name, **interval(z.delta)))
    u = read("updates")
    for (m, kind), z in u.groupby(["model", "kind"]):
        a = z.pivot(index="seed", columns="key", values="obj_delta")
        items.append(dict(group=kind, label=m, **interval(a.selective - a.CPA)))
    b = read("blocks")
    for k in [
        "obj",
        "obj_all",
        "arm",
        "leak",
        "angle",
        "cross",
        "restored",
        "filtered",
    ]:
        v = b.query("case=='scarce' and h==10 and group=='all'")
        items.append(dict(group="block", label=k, **interval(v[k])))
    intervals = pd.DataFrame(items)
    intervals.to_csv(E / "diagnostics.csv", index=False)
    print(
        intervals.query("group in ['all','matched','direct','ema','block']")
        .round(7)
        .to_string(index=False)
    )
    (E / "decision.json").write_text(
        json.dumps(
            dict(
                screen=json.loads((E / "gate.json").read_text()),
                threshold=threshold,
                diagnostics=decision,
                trained_selective=0,
                prospective_donors=0,
                new_training_seeds=0,
                confirmation=0,
                visual=0,
                decision="stop",
            ),
            indent=2,
        )
        + "\n"
    )
    # Prior recovery cohort. Reproduce only the recorded time resolution.
    prev = OLD.parents[1] / "use" / "evidence"
    donor = pd.read_csv(prev / "bank.csv")
    names = ["H1", "H10", "C10"]
    hrows = []
    for name in names:
        meta = json.loads(
            (prev / "models" / "joint_40_recovery" / (name + ".json")).read_text()
        )
        r = json.loads(
            (prev / "models" / "joint_40_recovery" / "receipt.json").read_text()
        )
        assert r["seeds"] == donor.seed.tolist()
        for step, scores in [[0, r["prefix"][0][1]]] + meta["curves"]:
            for s, (arm, obj) in zip(r["seeds"], scores):
                hrows.append(
                    dict(
                        method=name,
                        step=step,
                        seed=s,
                        arm=arm,
                        obj=obj,
                        joint=arm >= 0.7 and obj >= 0.7,
                    )
                )
    h = pd.DataFrame(hrows)
    h.to_csv(E / "history.csv", index=False)
    print(h.groupby(["method", "step"]).agg({"joint": "sum", "obj": "mean"}))
    print("decision", decision)


if __name__ == "__main__":
    main()
