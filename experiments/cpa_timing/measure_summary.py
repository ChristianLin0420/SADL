"""Descriptive, paired checks complementing the frozen contrasts."""

from .analysis import *


def main():
    data = pd.read_csv(D / "curves.csv")
    z = data[(data["view"] == "Z") & (data.factor == "rotation")]
    print("rotation details")
    print(
        z[z.step == 5017]
        .groupby("arm")[["error", "raw", "relative", "r2", "rank", "motion"]]
        .mean()
        .round(4)
    )
    t = z.dropna(subset=["weak"])
    print("drift by branch across active visits")
    print(
        t.groupby("arm")
        .agg(
            weak=("weak", "median"),
            pos=("weak", lambda x: (x > 0).sum()),
            leak=("leak", "median"),
            over=("leak", lambda x: (x > 0.100001).sum()),
        )
        .round(5)
    )
    audit = pd.read_csv(D / "audit.csv")
    print(
        audit.groupby("arm")[["clip_total1", "clip_total2", "peak_gib"]].mean().round(3)
    )
    print("pulses projected, paired deltas")
    p = pd.read_csv(D / "pulses.csv")
    p = (
        p[p["view"] == "Z"]
        .drop(columns="view")
        .set_index(["arm", "launch", "seed", "offset"])
    )
    p = (p.loc["C"] - p.loc["H"]).reset_index()
    print(
        p.groupby(["launch", "offset"])[["pusher", "block", "rotation", "motion"]]
        .mean()
        .round(4)
    )
    print("disagreements")
    x = pd.read_csv(D / "pairs.csv")
    print(x[(x.split == "fresh") & (x.rule == "switch")].to_string(index=False))
    y = pd.read_csv(D / "sensitivity.csv")
    print(
        y[(y.pair == "CE-CL") & (y.group == "all")]
        .groupby("rule")[["delta", "idle_delta", "changed"]]
        .mean()
        .round(5)
    )
    print("geometry")
    f = data[(data["view"] == "Z") & (data.step == 5017)]
    print(f.groupby(["arm", "factor"]).error.mean().unstack().round(4))
    print("effect by training hardware")
    x = pd.read_csv(D / "by_device.csv")
    print(
        x[(x.pair == "CE-CL") & (x.group == "all") & (x.rule == "switch")].to_string(
            index=False
        )
    )
    r = pd.read_csv(D / "ranking.csv")
    print(
        r[r.split == "fresh"]
        .groupby("arm")[["rank", "eligible", "motion", "brier"]]
        .mean()
        .round(5)
    )
    heads = pd.read_csv(D / "heads.csv")
    print(
        heads.groupby("arm")[["paired_rms", "paired_change", "paired_success"]]
        .mean()
        .round(4)
    )
    print(heads.threshold.value_counts())
    print("large-motion orientations")
    q = pd.read_csv(D / "summary.csv")
    print(
        q[(q.rule == "switch") & (q.split == "large")][
            ["arm", "success", "angle", "pose", "block", "regret", "pusher"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        q[(q.rule == "switch") & (q.split == "fresh")][
            [
                "arm",
                "success",
                "angle",
                "pose",
                "block",
                "regret",
                "pusher",
                "idle",
                "travel",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        q[q.rule == "switch"]
        .pivot(index="arm", columns="split", values="success")
        .round(5)
    )
    print(
        q[q.split == "fresh"]
        .pivot(index="arm", columns="rule", values="success")
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    main()
