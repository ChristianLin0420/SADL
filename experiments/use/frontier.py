"""Descriptive linear capacity efficiency and arm matching at width three."""

import pandas as pd
from .targets import ROOT as E
from .replay import capacity
from .report import ci


def main():
    df = pd.concat(
        [
            pd.read_csv(E / f"scarce_11100_{name}_results.csv")
            for name in ("cal", "control")
        ]
    )
    rows = []
    for seed, g in df.groupby("seed"):
        _, B, t = capacity(seed, g.radius.iloc[0])
        for v in g.itertuples():
            rows.append(
                dict(
                    seed=seed,
                    method=v.method,
                    arm=v.arm,
                    obj=v.obj,
                    bound=(B - t * v.arm).min(),
                    slack=(B - t * v.arm).min() - v.obj,
                )
            )
    d = pd.DataFrame(rows)
    assert d.slack.min() > -1e-6
    d.to_csv(E / "slack.csv", index=False)
    z = {k: g.sort_values("seed").set_index("seed") for k, g in d.groupby("method")}
    candidate = z["C11"]
    comparisons = []
    for name, g in z.items():
        if name == "C11":
            continue
        gap = candidate.arm.mean() - g.arm.mean()
        comparisons.append(
            dict(
                method=name,
                gap=gap,
                matched=abs(gap) <= 0.01,
                **ci(candidate.obj - g.obj),
            )
        )
    for name in ["Light03", "Light06"]:
        a, z2 = z[name], z["H1"]
        weight = (candidate.arm.mean() - z2.arm.mean()) / (a.arm.mean() - z2.arm.mean())
        assert 0 <= weight <= 1
        comparisons.append(
            dict(
                method="blend_" + name,
                weight=weight,
                gap=0.0,
                matched=True,
                **ci(candidate.obj - weight * a.obj - (1 - weight) * z2.obj),
            )
        )
    pd.DataFrame(comparisons).to_csv(E / "matching.csv", index=False)
    print(d.groupby("method").mean(numeric_only=True).loc[["C11", "H11", "C00", "H1"]])
    print(ci(candidate.slack - z["H1"].slack))


if __name__ == "__main__":
    main()
