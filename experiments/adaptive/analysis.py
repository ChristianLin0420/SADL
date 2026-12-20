"""Matched seed inference. Do not pool bank or task rows as replicates."""

from pathlib import Path
import numpy as np, pandas as pd, json

E = Path("docs/mh_peira/conditional/adaptive/evidence")


def main():
    ci = {}
    for phase in ["confirm", "pilot", "dev"]:
        folder = E / phase
        df = pd.read_csv(folder / "choices.csv.gz")
        assert not df.duplicated(
            ["method", "head", "panel", "bank", "seed", "task"]
        ).any()
        a = df[(df.method == "fixed") & (df["head"] == "native")][
            ["seed", "panel", "bank", "task", "choice", "regret"]
        ]
        df = df.merge(
            a,
            on=["seed", "panel", "bank", "task"],
            suffixes=("", "_ref"),
            validate="many_to_one",
        )
        df["delta"] = df.regret - df.regret_ref
        df["harm"] = df.delta > 1.0e-10
        df["changed"] = df.choice != df.choice_ref
        df["gainful"] = df.delta < -1.0e-10
        cols = "regret avoidable expected hit travel mirror harm gainful changed delta".split()
        group = df.groupby(["panel", "bank", "method", "head", "seed"])
        b = group[cols].mean()
        b["tail"] = group.delta.apply(lambda a: np.sort(a.to_numpy())[-5:].mean())
        b.to_csv(folder / "per_seed.csv")
        b.groupby(level=[0, 1, 2, 3]).mean().to_csv(folder / "summary.csv")
        t = pd.read_csv(folder / "learning.csv")
        t[t.step == 800].groupby(["k", "method"])[
            ["arm", "obj", "cond", "min_sv"]
        ].mean().to_csv(folder / "retention.csv")
        if phase != "confirm":
            continue
        for panel in ["balanced", "natural"]:
            z = b.loc[panel, "full"].sort_index()
            for h in ["capped", "switch", "native"]:
                for ctrl in [
                    "fixed.native",
                    "adaptive.native",
                    "pooled." + h,
                    "fixed." + h,
                    "direct." + h,
                    "adaptive.constant",
                    "adaptive.switch",
                    "free." + h,
                ]:
                    if ctrl == "adaptive." + h:
                        continue
                    gap = z.loc["adaptive", h] - z.loc[tuple(ctrl.split("."))]
                    for metric in ["regret", "travel", "hit", "expected"]:
                        ci[panel + " " + h + " " + ctrl + " " + metric] = gap[
                            metric
                        ].values
        ret = t[t.step == 800]
        for metric in ["obj", "arm"]:
            tab = ret.pivot(index="seed", columns="method", values=metric)
            for m in ["fixed", "free", "pooled", "direct"]:
                ci[metric + " " + m] = (tab.adaptive - tab[m]).values
    t = pd.read_csv(E / "controlled.csv.gz")
    a = t[t.step == 1600].merge(
        pd.read_csv(E / "posterior.csv"),
        on=["case", "fit", "seed", "method"],
        validate="one_to_one",
    )
    a.groupby(["case", "fit", "method"]).mean().to_csv(E / "mechanism.csv")
    for case in ["asym", "sym", "shift"]:
        b = (
            a[(a["case"] == case) & (a.fit == "joint")]
            .set_index(["method", "seed"])
            .sort_index()
        )
        for key in [
            "adaptive_H1",
            "adaptive_spectral",
            "fixed_previous",
            "direct_gain",
        ]:
            for metric in ["both", "integrated", "excess"]:
                ci[case + " " + key + " " + metric] = (
                    b.loc["adaptive_CPA"][metric] - b.loc[key][metric]
                ).values
    # Independent experiment cohorts. One joint max statistic over independent cohort bootstraps.
    # Use independent resampling for controlled seeds instead of pairing arbitrary seeds.
    x = pd.DataFrame(ci)
    sd = x.std() / 8
    rng = np.random.default_rng(70811)
    bootstrap = []
    for part in [x.iloc[:, :-36], x.iloc[:, -36:]]:
        reps = rng.multinomial(64, np.ones(64) / 64, 30000)
        bootstrap.append(reps @ (part - part.mean()).values / 64)
    q = np.quantile(
        abs(np.column_stack(bootstrap) / np.where(sd > 1.0e-12, sd, np.inf)).max(1),
        0.95,
    )
    out = pd.DataFrame(
        dict(
            mean=x.mean(), se=sd, lo=x.mean() - q * sd, hi=x.mean() + q * sd, critical=q
        )
    )
    out.index.name = "contrast"
    out.to_csv(E / "intervals.csv")
    print(len(out), q)


if __name__ == "__main__":
    main()
