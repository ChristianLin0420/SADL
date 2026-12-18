"""Six manuscript figures. All intervals resample paired seeds."""

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from .report import ci
from .evaluate import read
from .targets import ROOT as E

F = E.parent / "figures"
F.mkdir(exist_ok=True)
ink, teal, blue, red, gray = "#20384E", "#00846E", "#3069A1", "#BE532B", "#64788B"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "text.color": ink,
        "axes.edgecolor": "#BCC7D0",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E2E9ED",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 10.8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
    }
)


def start(a, b):
    f, axes = plt.subplots(1, 2, figsize=(9.2, 3.65))
    f.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.25, wspace=0.35)
    for ax, t in zip(axes, [a, b]):
        ax.set_title(t, pad=11)
    return axes


def end(name, note):
    plt.gcf().text(0.08, 0.025, note, fontsize=8, color=gray)
    for ext in ["png", "pdf"]:
        plt.savefig(F / (name + "." + ext), dpi=195, bbox_inches="tight")
    plt.close()


def points(ax, x, values, c, label, fmt="o"):
    d = pd.DataFrame([ci(v) for v in values])
    ax.errorbar(
        x,
        d["mean"],
        yerr=[d["mean"] - d.lo, d.hi - d["mean"]],
        color=c,
        capsize=2,
        fmt=fmt,
        ms=4.4,
        label=label,
    )


def forest(ax, t, names, axis):
    for i, r in enumerate(t):
        c = blue if r["lo"] > 0 else red if r["hi"] < 0 else gray
        ax.plot([r["lo"], r["hi"]], [i, i], c=c, lw=2)
        ax.scatter(r["mean"], i, c=c, s=20, zorder=3)
    ax.axvline(0, color=ink, lw=0.8)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel(axis)


def frame(s):
    return pd.read_csv(E / (s + ".csv"))


def early():
    a, b = start(
        "A   Regret by forecasting assumption", "B   Same forecaster, different score"
    )
    v = frame("paths_scarce")
    stages = [
        "trained",
        "expected_code",
        "expected_cost",
        "realized",
        "physical_expected",
        "physical_realized",
    ]
    for j, (m, c) in enumerate(zip(["H1", "KeepC", "HeadC"], [gray, blue, teal])):
        z = v[(v.method == m) & (v.metric == "whole")]
        points(
            a,
            np.arange(6) + (j - 1) * 0.14,
            [z[z.stage == k].regret for k in stages],
            c,
            m,
        )
    a.set_xticks(
        range(6),
        ["Learned", "Mean\ncode", "Mean\ncost", "Realized", "Mean\nphysical", "Oracle"],
    )
    a.set_ylabel("Object distance above oracle")
    a.legend(ncol=3, loc="upper right")
    a.set_ylim(-0.015, 0.35)
    q = v[v.method == "HeadC"]
    for j, (m, c) in enumerate(zip(["whole", "target"], [teal, red])):
        z = q[q.metric == m]
        points(
            b,
            np.arange(4) + (j - 0.5) * 0.2,
            [z[z.stage == k].regret for k in stages[:4]],
            c,
            m,
        )
    b.set_xticks(range(4), ["Learned", "Mean code", "Mean cost", "Realized"])
    b.set_ylabel("Regret with checked CPA + head")
    b.legend()
    end(
        "01_paths",
        "32 archived seeds · width 3 · 32 independent planning rollouts per candidate · 95% seed intervals · realized paths use hindsight",
    )
    a, b = start(
        "A   Activation and object specificity", "B   Local stability of the arm"
    )
    items = ["scarce", "none", "variable", "slow", "background"]
    series = [frame(case + "_11000") for case in items]
    x = np.arange(len(items))
    a.bar(
        x,
        [d.active.mean() for d in series],
        color="#D8E7EE",
        label="Active",
        width=0.65,
    )
    for i, k in enumerate(["full", "single"]):
        points(
            a,
            x + (i - 0.5) * 0.2,
            [(d[k + "0"] + d[k + "1"]) / 2 for d in series],
            [teal, red][i],
            ["1 + 5", "1 only"][i],
        )
    a.set_xticks(x, ["Scarce", "None", "Fast", "Slow", "Persistent"])
    a.set_ylim(-0.04, 1.24)
    a.set_ylabel("Fraction of seeds or object overlap")
    a.legend(ncol=3, loc="upper center")
    u = frame("curvature").query("mode=='pure'")
    for h, c, label in [(0, gray, "H1"), (10, teal, "CPA")]:
        d = u[u.h == h]
        b.plot(d.strength, d.formula, color=c, label=label)
        b.scatter(d.strength, d.finite, color=c, s=24)
    b.axhline(0, color=ink, lw=0.8)
    b.axvline(0.05, color=red, ls="--", lw=1)
    b.set(xlabel="Retention weight", ylabel="Profiled angular curvature")
    b.legend()
    end(
        "02_targets",
        "16 development seeds · 95% intervals · fixed observation metric · right panel shows analytic curves and finite differences",
    )
    a, b = start(
        "A   Readout and available capacity", "B   Recovery after verified loss"
    )
    d = frame("slack")
    for m, c in [("H1", gray), ("H11", blue), ("C11", teal), ("Light03", red)]:
        z = d[d.method == m]
        a.scatter(z.arm, z.obj, color=c, s=8, alpha=0.34)
        a.scatter(
            z.arm.mean(),
            z.obj.mean(),
            marker="D",
            s=43,
            color=c,
            label=m,
            edgecolor="white",
        )
    a.axhline(0.7, color=gray, ls="--", lw=0.9)
    a.axvline(0.7, color=gray, ls="--", lw=0.9)
    a.set(xlabel="Arm R²", ylabel="Object R²")
    a.legend(ncol=2, loc="lower left")
    folder = E / "models" / "joint_40_recovery"
    if folder.exists() and (folder / "C11.json").exists():
        prefix = read(folder / "receipt.json")["prefix"][0][1]
        for m, c in [("H1", gray), ("H11", blue), ("C00", red), ("C11", teal)]:
            curves = read(folder / (m + ".json"))["curves"]
            points(
                b,
                [0] + [q[0] for q in curves],
                [np.array(v)[:, 1] for v in [prefix] + [q[1] for q in curves]],
                c,
                m,
                "o-",
            )
        b.axhline(0.7, color=gray, ls="--", lw=0.9)
        b.legend(ncol=2, loc="lower right")
        b.set(xlabel="Continuation updates", ylabel="Object R²")
        end(
            "03_capacity",
            "Left · 32 calibration seeds, diamonds show means · right · 68 archived checkpoints, 95% seed intervals · dashed threshold .70",
        )
    else:
        plt.close()
    df = frame("scarce_11100_cal_results")
    m = {k: v.set_index("seed") for k, v in df.groupby("method")}
    a, b = start("A   Incremental object readout", "B   Incremental physical regret")
    comparisons = [
        ("C10", "C00"),
        ("C11", "C10"),
        ("H10", "H00"),
        ("H11", "H10"),
        ("C11", "H11"),
        ("C11", "H1"),
    ]
    for ax, k in [(a, "obj"), (b, "regret")]:
        forest(
            ax,
            [ci(m[x][k] - m[y][k]) for x, y in comparisons],
            [x + " − " + y for x, y in comparisons],
            "Δ object R²   ·   higher is better"
            if k == "obj"
            else "Δ distance   ·   lower is better",
        )
    end(
        "04_factorial",
        "32 calibration seeds · paired 95% intervals · C = CPA, H = H1 with head · first digit enables retention, second enables predictive use",
    )
    a, b = start(
        "A   Response error during contact", "B   Response error in free motion"
    )
    names = ["H1", "H00", "H11", "C00", "C10", "C01", "C11"]
    for ax, k in [(a, "hit"), (b, "free")]:
        points(ax, np.arange(len(names)), [m[n][k] for n in names], teal, k)
        ax.set_xticks(range(len(names)), names)
        ax.axhline(m["H1"][k].mean(), color=red, ls="--", lw=1)
        ax.set_ylabel("Normalized squared error")
    end(
        "05_response",
        "32 calibration seeds · 95% intervals · central differences ±.01 · lower is better · dashed line shows ordinary H1",
    )
    a, b = start(
        "A   Why goal sensitivity can improve", "B   Reachable and achieved success"
    )
    z = frame("decomposition")
    labels = ["H1", "C00", "C10", "H11"]
    for j, (k, c, name) in enumerate(
        [
            ("pair_cost", red, "Pair cost"),
            ("assignment_credit", blue, "Credit"),
            ("correct", teal, "Net regret"),
        ]
    ):
        d = z[z.metric == k].set_index("reference").loc[labels]
        a.errorbar(
            np.arange(4) + (j - 1) * 0.16,
            d["mean"],
            yerr=[d["mean"] - d.lo, d.hi - d["mean"]],
            fmt="o",
            color=c,
            capsize=2,
            label=name,
        )
    a.axhline(0, color=ink, lw=0.8)
    a.set_xticks(range(4), labels)
    a.set(xlabel="C11 minus comparator", ylabel="Change in physical distance")
    a.legend(ncol=3, loc="upper center")
    a.set_ylim(-0.014, 0.03)
    v = frame("scarce_11100_cal_results")
    names = ["H1", "H11", "C00", "C10", "C11"]
    points(
        b,
        np.arange(6),
        [m[k].success * 100 for k in names] + [m["C11"].coverage * 100],
        teal,
        "Success",
    )
    b.set_xticks(range(6), names + ["Oracle"])
    b.set_ylabel("Goals within .20 distance (%)")
    b.set_yscale("log")
    b.set_yticks([1, 2, 3, 5, 10, 20, 40], ["1", "2", "3", "5", "10", "20", "40"])
    b.set_ylim(1, 45)
    end(
        "06_goals",
        "32 paired calibration seeds · 95% intervals · left averages mirrored goals, net = cost − credit · right uses original goals, log scale",
    )


if __name__ == "__main__":
    early()
