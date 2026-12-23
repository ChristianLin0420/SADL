"""Report figures from frozen tables. Run after analyze and audit."""

from .verify import O
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np
from matplotlib.lines import Line2D

navy, teal, rust, grey = "#17324D", "#008375", "#C04A29", "#617688"
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#A8BAC5",
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": grey,
        "ytick.color": navy,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
        "axes.titlepad": 13,
        "axes.axisbelow": True,
        "ytick.major.size": 0,
    }
)


def table(name):
    return pd.read_csv(O / f"{name}.csv")


def pair():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 3.8))
    fig.subplots_adjust(left=0.115, right=0.98, bottom=0.24, top=0.84, wspace=0.46)
    for ax in [a, b]:
        ax.grid(axis="x", color="#E3EBED")
        ax.axvline(0, c=grey, lw=0.9)
    return fig, a, b


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(
            O / (name + "." + ext), dpi=200, bbox_inches="tight", pad_inches=0.15
        )
    plt.close(fig)


def legend(fig, items):
    fig.legend(
        [Line2D([], [], marker="o", color=c, lw=0) for c, label in items],
        [label for c, label in items],
        loc="lower center",
        frameon=False,
        ncol=len(items),
    )


def forecast():
    f = table("feasibility").query("phase=='101'")
    r = table("intervals").query("phase=='101' and metric=='interaction'")
    fig, a, b = pair()
    y = np.arange(4)[::-1]
    for ax in a, b:
        ax.set_yticks(y, f.seed)
        ax.set_ylim(-0.55, 3.55)
    a.set_title("A   Predicted and measured gain")
    a.axvline(20, color=rust, ls="--", lw=1.3)
    a.text(19.3, 3.27, "required 20", color=rust, ha="right", fontsize=9)
    a.hlines(
        y, f.actual_interaction * 1e3, f.pred_interaction * 1e3, color="#BBCFD4", lw=2
    )
    for k, c in [
        ("pred_interaction", navy),
        ("fresh_cross", grey),
        ("actual_interaction", teal),
    ]:
        a.scatter(f[k] * 1e3, y, color=c, zorder=4, s=58)
    a.set_xlabel("Normalized interaction gain  (× 10⁻³)")
    a.set_xlim(-3, 28)
    b.set_title("B   Fresh risk reduction, enlarged")
    b.errorbar(
        r.estimate * 1e3,
        y,
        xerr=np.array([r.estimate - r.lo, r.hi - r.estimate]) * 1e3,
        fmt="o",
        capsize=4,
        color=teal,
        lw=2,
    )
    b.set_xlabel("95% paired interval  (× 10⁻³)")
    b.set_xlim(-2.25, 2.7)
    legend(
        fig,
        [
            (navy, "Selected moment estimate"),
            (grey, "Fresh moment estimate"),
            (teal, "Fresh risk reduction"),
        ],
    )
    save(fig, "forecast")


def synthetic():
    d = table("synthetic_paired").query("case=='alias'")
    fig, a, b = pair()
    for ax, metric, title in [
        (a, "response", "A   Response readout improves"),
        (b, "regret", "B   Regret depends on the system"),
    ]:
        ax.set_title(title)
        ax.set_yticks([2, 1, 0], ["Rare contact", "Frequent contact", "Oscillator"])
        ax.set_ylim(-0.55, 2.55)
        for j, (m, col) in enumerate(
            [("joint", teal), ("state", navy), ("shuffle", grey)]
        ):
            z = (
                d[(d.method == m) & (d.metric == metric)]
                .set_index("world")
                .loc[["rare", "frequent", "osc"]]
            )
            ax.errorbar(
                z.delta,
                np.arange(3)[::-1] + 0.23 * (1 - j),
                xerr=[z.delta - z.lo, z.hi - z.delta],
                fmt="o",
                ms=5,
                lw=1.6,
                capsize=3,
                color=col,
            )
    a.set_xlabel("Change in response R² vs H1  (higher is better)")
    b.set_xlabel("Change in regret vs H1  (lower is better)")
    legend(fig, [(teal, "Joint"), (navy, "State only"), (grey, "Shuffle")])
    save(fig, "synthetic")


def transfer():
    fig, a, b = pair()
    a.set_title("A   How much fits in one direction?")
    t = (
        table("geometry")
        .query("split=='eval' and initial=='alias'")
        .groupby(["eps", "overlap"])
        .mean(numeric_only=True)
        .reset_index()
    )
    x = np.linspace(0, 1, 501)
    for ep, c in [(0.01, navy), (0.1, teal)]:
        s = np.maximum(x, np.sqrt(np.maximum(0, 1 - x * x - ep)))
        a.plot(x, (x * s + np.sqrt((1 - x * x) * (1 - s * s))) ** 2, c=c, lw=2)
        z = t[t.eps == ep]
        a.scatter(z.overlap, z.found, color=c, edgecolors="white", zorder=5)
    a.set_xlabel("State and response overlap")
    a.set_ylabel("Best response energy")
    a.legend(
        handles=[
            Line2D([], [], color=c, label=l)
            for c, l in [(navy, "Loss budget .01"), (teal, "Loss budget .10")]
        ],
        frameon=False,
        loc="lower right",
        fontsize=9,
    )
    b.set_title("B   Fresh alignment and cost")
    d = (
        table("decomposition")
        .query("k=='101' and target=='interaction'")
        .groupby("method")
        .mean(numeric_only=True)
        .loc[["joint", "original", "shuffle"]]
    )
    y = np.arange(3)[::-1]
    b.barh(y, d.alignment * 1e3, color=teal, height=0.42)
    b.barh(y, -d.cost * 1e3, color=rust, height=0.42)
    b.scatter(d.gain * 1e3, y, c=navy, s=55, edgecolor="white", zorder=4)
    b.set_yticks(y, ["Joint", "Original", "Shuffle"])
    b.set_ylim(-0.5, 2.5)
    b.set_xlabel("Gain over retained 191 coordinates  (× 10⁻³)")
    b.legend(
        handles=[
            Line2D([], [], color=c, marker="o", lw=0, label=l)
            for c, l in [(rust, "Cost"), (teal, "Alignment"), (navy, "Net gain")]
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    save(fig, "mechanism")


def decisions():
    fig, a, b = pair()
    d = table("decision_contrasts").query("metric=='joint'")
    y = np.array([2, 1, 0])
    panels = ["natural", "paired", "conflict"]
    for ax in a, b:
        ax.set_yticks(y, ["Natural", "Both poses", "Conflict pair"])
        ax.set_ylim(-0.55, 2.55)
    a.set_title("A   Forced replacement vs controls")
    for i, (base, c) in enumerate(
        [("original", teal), ("state", navy), ("shuffle", grey)]
    ):
        z = d[d.base == base].set_index("panel").loc[panels]
        a.errorbar(
            z.estimate * 100,
            y + 0.23 * (1 - i),
            xerr=np.array([z.estimate - z.low, z.high - z.estimate]) * 100,
            color=c,
            capsize=3,
            lw=1.6,
            fmt="o",
            ms=5,
        )
    a.set_xlabel("Success change  (percentage points)")
    b.set_title("B   Outcomes changed vs original")
    z = (
        table("downstream")
        .query("method=='joint' and head=='actual'")
        .groupby("panel")
        .sum(numeric_only=True)
        .loc[panels]
    )
    for side, col, sig in [("better", teal, 1), ("worse", rust, -1)]:
        b.barh(y, z[side] * sig, color=col, height=0.42)
        for yy, v in zip(y, z[side]):
            b.text(
                (v + 2.5) * sig,
                yy,
                f"{v:.0f}",
                ha="center",
                va="center",
                color=col,
                fontweight="bold",
            )
    b.set_xlim(-27, 31)
    b.set_xlabel("Losses  ←   seed–root outcomes   →  Wins")
    legend(fig, [(teal, "vs original"), (navy, "vs state only"), (grey, "vs shuffle")])
    save(fig, "decisions")


if __name__ == "__main__":
    forecast()
    synthetic()
    transfer()
    decisions()
