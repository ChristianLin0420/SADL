"""Publication figures rebuilt directly from seed-level records."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
from .screen import E

F = E.parent / "figures"
F.mkdir(exist_ok=True)
ink = "#162E43"
gray = "#607487"
teal = "#00796E"
red = "#BE4929"
blue = "#3767AC"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b1bfc7",
        "xtick.color": gray,
        "ytick.color": gray,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "legend.frameon": False,
    }
)


def setup(names, size=(10.2, 4.05)):
    f, axs = plt.subplots(1, len(names), figsize=size)
    for a, t in zip(axs, names):
        a.set_title(t, loc="left", pad=12)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#E4EBED", lw=0.8)
    return f, axs


def save(f, key, note):
    f.tight_layout(w_pad=2, rect=(0.005, 0.06, 0.995, 1))
    f.text(0.016, 0.025, note, fontsize=8, color=gray)
    for ext in ["pdf", "png"]:
        f.savefig(F / (key + "." + ext), dpi=190)
    plt.close(f)


def line(a, arr, x, label, c, marker="o"):
    y = arr.mean(0)
    err = arr.std(0, ddof=1) / np.sqrt(len(arr))
    a.fill_between(x, y - err, y + err, color=c, alpha=0.12, lw=0)
    a.plot(x, y, marker=marker, ms=4, lw=1.8, color=c, label=label)


def point(a, df, metric, methods, colors, labels):
    for i, (m, c) in enumerate(zip(methods, colors)):
        z = df[df.method == m][metric]
        a.errorbar(i, z.mean(), yerr=z.sem(), color=c, fmt="o", capsize=4, ms=7)
    a.set_xticks(range(len(labels)), labels)
    a.axhline(df[df.method == methods[0]][metric].mean(), color=gray, ls="--", lw=0.8)
    a.margins(x=0.14, y=0.14)


def make():
    df = pd.read_csv(E / "scarce_11200_dev.csv")
    archived = pd.read_csv(E / "screen11000.csv").query("stratum=='balanced'")
    f, (a, b) = setup(
        [
            "A   Successful action in first k ranks",
            "B   Physical regret of the first choice",
        ]
    )
    m = ["C10", "code", "projected", "physical"]
    cols = [gray, blue, teal, ink]
    labels = ["C10", "Code*", "Target*", "Physical*"]
    for k, c, l in zip(m, cols, labels):
        z = archived[archived.method == k]
        line(
            a, z[["top1", "top4", "top8", "top16", "top32"]].values, np.arange(5), l, c
        )
    a.set_xticks(range(5), ["1", "4", "8", "16", "32"])
    a.set_xlabel("Number of candidates kept")
    a.set_ylabel("Banks with a success")
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.legend(loc="lower right", fontsize=8)
    point(b, archived, "regret", m, cols, labels)
    b.set_ylabel("Excess object distance")
    b.set_ylim(0, 0.31)
    save(
        f,
        "01_screen",
        "Archived development · 16 seeds × 96 starts · ±1 SE across seeds · *true state and 128 independent futures · CPU replay",
    )
    f, (a, b) = setup(
        [
            "A   Projected cost by predicted rank",
            "B   Components at the selected action",
        ]
    )
    z = pd.read_csv(E / "ranks.csv").query("method=='CS'")
    for k, l, c in [
        ("predicted", "Learned score", red),
        ("expected", "Projected cost*", teal),
        ("physical", "Physical cost*", ink),
    ]:
        line(
            a,
            z.pivot(index="seed", columns="order", values=k).values,
            np.arange(1, 33),
            l,
            c,
            None,
        )
    a.axhline(0, color=gray, lw=0.9, ls="--")
    a.set_xlabel("Rank from learned score  (1 = selected)")
    a.set_ylabel("Distance relative to bank mean")
    a.legend(fontsize=8)
    z = pd.read_csv(E / "diagnostics.csv").query("method=='CS'")
    for j, (cols, l, c) in enumerate(
        [
            (["e_hat", "b_hat", "predicted"], "Learned", red),
            (["e_true", "b_true", "actual"], "Projected*", teal),
        ]
    ):
        b.bar(
            np.arange(3) + (j - 0.5) * 0.34,
            z[cols].mean(),
            yerr=z[cols].sem(),
            capsize=3,
            width=0.32,
            label=l,
            color=c,
        )
    b.axhline(0, color=ink, lw=0.9)
    b.set_xticks(range(3), ["Even cost", "Benefit", "Net cost"])
    b.set_ylabel("Distance relative to bank mean")
    b.legend(fontsize=8, loc="lower left")
    b.set_ylim(-0.205, 0.20)
    save(
        f,
        "02_cost",
        "Structured CPA · 16 seeds × 96 starts · ±1 SE · *independent Monte Carlo reference (128 draws) · GPU 0 training, CPU audit",
    )
    curves = pd.read_csv(E / "scarce_11200_dev_curves.csv")
    cap = pd.read_csv(E / "capacity.csv")
    f, (a, b) = setup(
        ["A   Object readout through training", "B   Allocation at the final update"]
    )
    for m, c in [("H1", gray), ("C00", teal), ("HS", blue), ("CS", red)]:
        z = curves.query("method==@m").pivot(index="seed", columns="step", values="obj")
        line(a, z.values, z.columns.to_numpy(), m, c)
        v = cap.query("method==@m")
        b.errorbar(
            v.arm.mean(),
            v.obj.mean(),
            xerr=v.arm.sem(),
            yerr=v.obj.sem(),
            fmt="o",
            capsize=3,
            color=c,
            label=m,
        )
    a.axvline(150, lw=0.9, color=gray, ls="--")
    a.text(160, 0.02, "Shared prefix ends", color=gray, fontsize=8)
    a.axhline(0.7, color=gray, ls="--", lw=0.8)
    a.text(10, 0.72, "Readability threshold", fontsize=8)
    a.legend(ncol=2, fontsize=8, loc="lower right")
    a.set_ylim(-0.12, 0.82)
    a.set_ylabel("Object probe R²")
    a.set_xlabel("Updates")
    bound = cap.query("method=='CS'").at97
    b.errorbar(
        0.97,
        bound.mean(),
        yerr=bound.sem(),
        fmt="^",
        ms=7,
        color=ink,
        capsize=3,
        label="Bound at .97",
    )
    b.set_xlabel("Arm probe R²")
    b.set_ylabel("Object probe R²")
    b.legend(ncol=2, fontsize=8, loc="center left")
    b.set_xlim(0.93, 0.99)
    save(
        f,
        "03_content",
        "Width three · 16 paired development seeds · ±1 SE · bound uses sample projection and a fixed arm floor · NVIDIA L20Y, GPU 0",
    )
    f, (a, b) = setup(
        ["A   Regret differences, lower is better", "B   Success among feasible banks"],
        (10.6, 4.25),
    )
    pairs = pd.read_csv(E / "contrasts.csv").iloc[[2, 3, 4, 5, 6, 8]]
    for i, r in enumerate(pairs.itertuples()):
        a.plot([r.family_lo, r.family_hi], [i, i], color=gray, lw=1.8)
        a.scatter(r.mean, i, color=red if r.family_lo > 0 else gray, s=42, zorder=3)
    a.axvline(0, color=ink, lw=0.9, ls="--")
    a.set_yticks(
        range(6),
        ["CS − H1", "CS − HS", "Interaction", "CS − C10", "CS − CD", "CS − own whole"],
    )
    a.invert_yaxis()
    a.set_xlabel("Difference in excess distance")
    point(
        b,
        df,
        "feasible_success",
        ["H1", "H10", "C10", "HD", "CD", "HS", "CS"],
        [gray, blue, teal, blue, teal, blue, red],
        ["H1", "H10", "C10", "HD", "CD", "HS", "CS"],
    )
    b.yaxis.set_major_formatter(PercentFormatter(1, 0))
    b.set_ylim(0, 0.115)
    b.set_ylabel("Conditional success")
    save(
        f,
        "04_effects",
        "16 paired seeds · A: exploratory 95% simultaneous bootstrap bands across nine contrasts · B: ±1 SE · 32 candidates · GPU 0",
    )
    f, (a, b) = setup(["A   Mirrored goal accounting", "B   Regret by start condition"])
    names = ["H10", "C10", "HD", "CD", "HS", "CS"]
    for m, c, l in zip(
        names,
        [blue, teal, blue, teal, blue, red],
        [(6, -13), (-24, 6), (-22, 8), (4, -13), (5, 3), (-21, -13)],
    ):
        v = df[df.method == m]
        a.errorbar(
            v.credit.mean(),
            v.cost.mean(),
            xerr=v.credit.sem(),
            yerr=v.cost.sem(),
            fmt="o",
            color=c,
            capsize=3,
        )
        a.annotate(
            m,
            (v.credit.mean(), v.cost.mean()),
            xytext=l,
            textcoords="offset points",
            fontsize=9,
            color=c,
        )
    a.set_xlabel("Assignment credit  (higher is better)")
    a.set_ylabel("Pair cost  (lower is better)")
    a.margins(0.24, 0.18)
    for i, (m, c) in enumerate([("C10", teal), ("CD", blue), ("CS", red)]):
        z = df[df.method == m][["contact_regret", "near", "far", "natural"]]
        b.bar(
            np.arange(4) + (i - 1) * 0.25,
            z.mean(),
            width=0.23,
            yerr=z.sem(),
            capsize=2,
            color=c,
            label=m,
        )
    b.legend(fontsize=8)
    b.set_xticks(range(4), ["Contact", "Near", "Far", "Natural"])
    b.set_ylabel("Excess distance")
    save(
        f,
        "05_mechanism",
        "16 paired development seeds · ±1 SE · 32 starts per balanced stratum and 96 separate natural starts · GPU 0",
    )
    paths = pd.read_csv(E / "paths.csv.gz")
    ends = paths.query("t==5 and goal<32").pivot(
        index=["seed", "goal"], columns="method", values="distance"
    )
    success = ends[(ends.CS <= 0.2) & (ends.whole > 0.2)]
    fail = ends[(ends.CS > 0.2) & (ends.whole <= 0.2)]
    f, axs = setup(
        [
            "A   Structured succeeds, whole fails",
            "B   Whole succeeds, structured fails",
        ],
        (10.4, 4.8),
    )
    picks = []
    for sub, a in zip([success, fail], axs):
        seed, goal = sub.index[0]
        picks.append((seed, goal, len(sub)))
        for m, c, label in [("whole", teal, "Whole"), ("CS", red, "Structured")]:
            p = paths.query("seed==@seed and goal==@goal and method==@m").sort_values(
                "t"
            )
            a.plot(p.ax, p.ay, color=c, lw=1.25, marker=".", ls="--")
            a.plot(
                p.ox,
                p.oy,
                color=c,
                lw=2,
                marker="o",
                ms=3,
                label=f"{label}   {p.distance.iloc[0]:.2f}",
            )
        row = p.iloc[0]
        a.add_patch(plt.Circle((row.gx, row.gy), 0.2, color=gray, alpha=0.13))
        a.scatter(row.gx, row.gy, c=ink, marker="*", s=90, zorder=5)
        a.scatter(row.ox, row.oy, c=ink, s=26, zorder=6)
        a.set_aspect("equal", adjustable="datalim")
        a.legend(fontsize=8, loc="best")
        a.set_xlabel(f"x position   ·   seed {seed}, task {goal}")
        a.set_ylabel("y position")
        a.margins(0.22)
    print("examples", picks)
    save(
        f,
        "06_paths",
        "First discordant contact cases · same CS weights · solid object, dashed arm · dot start, star goal · final distance in legend · CPU replay",
    )


if __name__ == "__main__":
    make()
