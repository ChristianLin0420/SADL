"""Regenerate manuscript panels directly from the paired analyses."""

from .eval import ROOT as E
from .report import scores
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

F = E.parent / "figures"
F.mkdir(exist_ok=True)
ink = "#1E3448"
blue = "#2467A4"
teal = "#008370"
rust = "#BE542B"
gray = "#687789"
mpl.rcParams.update(
    {
        "font.size": 9.3,
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#C2CDD4",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "axes.titlepad": 10,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.grid": True,
        "grid.color": "#E7EDF2",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
    }
)


def read(n):
    return pd.read_csv(E / (n + ".csv"))


def start(a, b, height=3.25):
    fig, axes = plt.subplots(1, 2, figsize=(9.1, height), layout="constrained")
    for ax, title in zip(axes, [a, b]):
        ax.set_title(title)
    return axes


def end(name):
    for ext in ["pdf", "png"]:
        plt.savefig(F / (name + "." + ext), dpi=205)
    plt.close()


def err(ax, x, d, c, label=None, fmt="o-"):
    ax.errorbar(
        x,
        d["mean"],
        yerr=[d["mean"] - d.lo, d.hi - d["mean"]],
        color=c,
        fmt=fmt,
        capsize=2,
        label=label,
        lw=1.65,
        ms=4.4,
    )


def forest(ax, d, xlabel, ref=None):
    for j, (_, r) in enumerate(d.iterrows()):
        c = teal if r.lo > 0 else rust if r.hi < 0 else gray
        ax.plot([r.lo, r.hi], [j, j], c=c, lw=2)
        ax.scatter(r["mean"], j, c=c, s=22, zorder=3)
    ax.axvline(0, color=ink, lw=0.9)
    if ref is not None:
        ax.axvline(ref, color=rust, lw=1, ls="--")
    ax.set_yticks(range(len(d)), d.index)
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()


def early():
    d = read("path").query(
        "method=='CheckCPA' and metric=='gain' and group=='hit' and h==1"
    )
    a, b = start(
        "A   Contact response through the model", "B   Matched branches at width four"
    )
    for case, col, label in zip(
        ["scarce", "joint", "easy", "background"],
        [teal, blue, gray, rust],
        ["k = 3", "k = 4", "k = 6", "Persistent"],
    ):
        r = (
            d[d.case == case]
            .set_index("stage")
            .loc[["oracle", "encoded", "predicted", "refit"]]
        )
        err(a, range(4), r, col, label)
    a.set_xticks(range(4), ["Physics", "Encoded", "Predicted", "Refit"])
    a.set_ylabel("Signed response   (ideal = 1)")
    a.legend(loc="upper right")
    d = read("examples").query("case=='joint' and group=='hit' and h==1")
    for r, c, name in zip(
        d.itertuples(), [ink, teal, rust], ["Physics", "Encoded", "Predicted"]
    ):
        b.plot([0, r.dx], [0, r.dy], c=c, lw=2, marker="o", ms=5, label=name)
    b.set(
        xlabel="Object x difference", ylabel="Object y difference", ylim=(-0.003, 0.001)
    )
    b.legend(loc="lower right")
    end("01_path")
    a, b = start(
        "A   Curvature at the arm solution", "B   Does the response subspace repeat?"
    )
    d = read("curvature").query("history==10")
    for k, c, label in zip(
        ["object", "tie", "incumbent"], [teal, gray, rust], ["Object", "Tied", "Arm"]
    ):
        t = d[d.case == k]
        a.plot(t.eta, t.formula, c=c, label=label)
        a.scatter(t.eta, t.finite, color=c, s=22)
    a.axhline(0, color=ink, lw=1)
    a.set(xlabel="Response weight", ylabel="Angular curvature")
    a.legend(loc="upper left")
    d = read("overlap")
    err(b, np.arange(4), d, blue, "Paired folds", "o")
    b.scatter(np.arange(4), d.null95, c=rust, marker="_", s=240, label="Shifted 95th")
    b.axhline(0.50, lw=1, c=gray, ls="--")
    b.set_xticks(range(4), ["No contact", "Scarce", "Persistent", "Actuator"])
    b.set(ylabel="Two-mode overlap", ylim=(0, 1.05))
    b.legend(loc="lower right")
    end("02_stability")


def final():
    M = read("means")
    s = M.query("case=='scarce'").set_index("method")
    d = read("confirm_scarce")
    a, b = start(
        "A   What the reward emphasizes", "B   Object readout across environments"
    )
    order = ["none", "scarce", "background", "variable"]
    t = (
        read("modes")
        .query("stage=='reward'")
        .groupby("case")
        .mean(numeric_only=True)
        .loc[order]
    )
    bottom = np.zeros(4)
    for k, c, legend in zip(
        ["obj", "bg", "arm"], [teal, rust, blue], ["Object", "Distractor", "Arm"]
    ):
        a.bar(np.arange(4), t[k], bottom=bottom, color=c, width=0.64, label=legend)
        bottom += t[k].values
    a.set_xticks(range(4), ["No contact", "Scarce", "Persistent", "Actuator"])
    a.legend(ncol=3, loc="upper left")
    a.set(ylim=(0, 1.18), ylabel="Share of mapped leading subspace")
    for i, (m, c) in enumerate(
        zip(["H1", "KeepC", "RH", "RC"], [gray, blue, rust, teal])
    ):
        vals = [scores(read("confirm_" + k).query("method==@m").obj) for k in order]
        err(b, np.arange(4) + (i - 1.5) * 0.16, pd.DataFrame(vals), c, m, "o")
    b.set_xticks(range(4), ["No contact", "Scarce", "Persistent", "Actuator"])
    b.set(ylabel="Object R²", ylim=(-0.33, 1.1))
    b.legend(ncol=4, loc="upper left")
    end("03_specificity")
    a, b = start(
        "A   Capacity trade-off at width three",
        "B   Policies matched on validation arm R²",
        3.65,
    )
    for m, c in zip(["H1", "KeepC", "RC"], [gray, blue, teal]):
        z = d[d.method == m]
        a.scatter(z.arm, z.obj, color=c, s=8, alpha=0.27)
        a.scatter(
            z.arm.mean(),
            z.obj.mean(),
            color=c,
            s=58,
            marker="D",
            edgecolor="white",
            label=m,
        )
    a.axhline(0.70, color=gray, ls="--", lw=1)
    a.axvline(0.70, color=gray, ls="--", lw=1)
    a.legend(loc="lower left")
    a.set(xlabel="Arm R²", ylabel="Object R²")
    q = read("matched").set_index("method").drop("RC")
    forest(b, q, "RC minus comparator, object R²   (99.5% CI)")
    end("04_capacity")
    a, b = start(
        "A   Compute and retained content", "B   Does the reward add to CPA?", 3.55
    )
    z = s.loc[["H1", "KeepH", "KeepC", "RH", "RC", "HeadH", "HeadC", "Clock"]]
    for j, m in enumerate(z.index):
        r = z.loc[m]
        a.barh(j, r.seconds, color=teal if m == "RC" else blue)
        a.barh(j, r.setup, left=r.seconds, color=rust)
        a.text(r.seconds + r.setup + 0.5, j, f"{r.obj:.3f}", va="center", fontsize=8.5)
    a.set_yticks(range(len(z)), z.index)
    a.invert_yaxis()
    a.set_xlabel("Batch seconds including setup   ·   labels show R²")
    a.set_xlim(0, (z.seconds + z.setup).max() * 1.22)
    q = read("factorial").query("case=='scarce' and metric=='obj'").set_index("effect")
    forest(b, q, "Object R² change   (paired 95% CI)")
    end("05_compute")
    a, b = start(
        "A   Physical regret on the same action bank",
        "B   Regret by starting distance",
        3.7,
    )
    q = read("contract").query("metric=='regret'").set_index("method")
    forest(a, q, "RC minus comparator   (lower is better)", -0.02)
    for i, (m, c) in enumerate(
        zip(["H1", "KeepC", "RC", "HeadH"], [gray, blue, teal, rust])
    ):
        vals = [scores(d[d.method == m][k]) for k in ("early", "near", "far")]
        err(b, np.arange(3) + (i - 1.5) * 0.13, pd.DataFrame(vals), c, m, "o")
    b.set_xticks(range(3), ["Contact", "Near miss", "Far"])
    b.set(ylabel="Distance above bank oracle")
    b.legend(loc="upper right", ncol=2)
    b.margins(y=0.22)
    end("06_decision")


if __name__ == "__main__":
    early()
    final()
