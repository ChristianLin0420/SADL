"""Figures for the development report, built from the public replay tables."""

from .analysis import *
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ink = "#172f46"
dark = "#385671"
teal = "#008071"
rust = "#c14d2a"
gold = "#b88214"
muted = "#54677a"
purple = "#785d9c"
gray = "#dce4e9"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.labelcolor": muted,
        "axes.titlecolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": gray,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "axes.titlepad": 9,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def df(k):
    return pd.read_csv(T / (k + ".csv"))


def grid(title, subtitle, rows=2, cols=2):
    fig, axs = plt.subplots(rows, cols, figsize=(11, 6.3), squeeze=False)
    fig.subplots_adjust(
        top=0.81, left=0.092, bottom=0.205, right=0.97, wspace=0.25, hspace=0.6
    )
    fig.text(0.043, 0.933, title, fontsize=17, weight="bold")
    fig.text(0.043, 0.877, subtitle, fontsize=10.3, color=muted)
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e7edf1")
    return fig, axs


def save(fig, key, note):
    fig.text(0.044, 0.033, note, fontsize=9, color=muted)
    for ext in ["pdf", "png"]:
        fig.savefig(T / (key + "." + ext), dpi=180)
    plt.close(fig)


def timeline():
    d = df("probes")
    fig, axs = grid(
        "Was object orientation readable before the intervention?",
        "Projected features   /   Relative error on 24 paths per factor, lower is better. Dotted lines mark the acquisition threshold.",
    )
    for i, s in enumerate(SEEDS):
        for j, domain in enumerate(["physical", "shifted"]):
            ax = axs[i, j]
            x = d.query(
                "seed==@s and layer=='Z' and domain==@domain and (label=='prefix' or label in ['H1','H2'])"
            ).sort_values("step")
            ax.set_title(
                str(s) + "    /    " + ["Original scenes", "Shifted scenes"][j]
            )
            ax.axhline(0.9, ls=":", color=muted)
            ax.axvspan(2304, 2560, color="#eef2f7")
            for name, k, c in [
                ("Rotation", "rotation", rust),
                ("Pusher", "agent", dark),
                ("Block translation", "block", teal),
            ]:
                ax.plot(x.step, x[k], marker="o", ms=4, c=c, lw=1.7, label=name)
            ax.set_xticks([256, 768, 1280, 1792, 2304, 2560])
            ax.set_ylim(
                0, max(1.3, x[["agent", "rotation", "block"]].max().max() * 1.13)
            )
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.14),
        ncol=3,
    )
    save(
        fig,
        "timeline",
        "Update 1,280 is the fixed prior visit. Shading marks two H1 continuation blocks. The 2,560 endpoint is a development checkpoint.",
    )


def margins():
    d = df("directions").query("method=='dynamic'")
    fig, axs = grid(
        "Fitting a mask and verifying it on separate episodes",
        "Dynamic CPA across the prefix   /   Positive margins and protected leakage at most 0.10 are both required.",
    )
    for j, s in enumerate(SEEDS):
        x = d.query("seed==@s")
        ax = axs[0, j]
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.axhline(1e-6, c=ink, lw=0.9, ls=":")
        ax.set_title(f"{s}    /    Worst normalized margin")
        for col, c, k in [
            ("margin", teal, "Fit"),
            ("check", rust, "Independent check"),
        ]:
            ax.plot(x.step, x[col], color=c, marker="o", ms=4, lw=1.4, label=k)
        ax.set_ylim(-1, 1)
        ax.set_yticks(
            [-0.1, -1e-4, 0, 1e-4, 0.1],
            labels=["−0.1", "−0.0001", "0", "0.0001", "0.1"],
        )
        ax.legend(ncol=2, loc="lower left", fontsize=8)
        ax = axs[1, j]
        ax.set_title("Protected leakage on check episodes")
        ax.axhspan(0, 0.1, color="#e6f3ee")
        ax.axhline(0.1, color=teal, ls=":")
        ax.plot(x.step, x.leak, c=dark, marker="o", ms=4)
        ax.set_ylim(-0.01, max(0.2, d.leak.max() * 1.12))
        for a in axs[:, j]:
            a.set_xticks([256, 768, 1280, 1792, 2304])
    save(
        fig,
        "margins",
        "Top panels use a symmetric log scale around zero. Green shading marks admissible leakage. A zero mask cannot pass the margin requirement.",
    )


def outcomes():
    d = df("decisions")
    g = df("guards")
    fig, axs = grid(
        "What changed after the guard?",
        "128 held-out validation starts per seed   /   Filled points show retained policies after fallback. Hollow points show the final proposals.",
        1,
        2,
    )
    for j, s in enumerate(SEEDS):
        ax = axs[0, j]
        x = d.query("seed==@s and visit==2").set_index("arm")
        keys = ["C", "S", "HP", "R", "L", "H"]
        ax.set_title(f"Seed {s}    /    Switched success")
        for y, k in enumerate(keys):
            p = x.loc[k, "success"]
            if k in ["C", "S", "HP"]:
                q = x.loc[k + "policy", "success"]
                ax.plot([p, q], [y, y], c=gray, lw=3)
                ax.scatter(p, y, s=120, fc="white", ec=rust, lw=1.6)
                ax.scatter(q, y, s=40, c=teal, zorder=4)
                ax.text(
                    max(p, q) + 0.011,
                    y,
                    f"{p:.1%}   →   {q:.1%}",
                    va="center",
                    fontsize=9,
                )
            else:
                ax.scatter(p, y, s=40, c=dark)
                ax.text(p + 0.011, y, f"{p:.1%}", va="center")
        x0 = d.query("visit==2").success
        ax.set_xlim(x0.min() - 0.03, x0.max() + 0.125)
        ax.set_yticks(
            range(6),
            labels=["CPA", "Spectral", "Matched H1", "Refreshed", "Local H1", "H1"],
        )
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlabel("Fraction of starts reaching the physical goal")
    save(
        fig,
        "outcomes",
        "A fallback to local H1 includes an EMA restart. It can differ from uninterrupted H1. Refreshed CPA is an unguarded baseline.",
    )


def preservation():
    g = df("guards")
    fig, axs = grid(
        "Two separate checks on the realized update",
        "Horizontal axis shows the larger of the pusher and object excess risks. Vertical axis shows action error change versus local H1.",
        1,
        2,
    )
    for j, s in enumerate(SEEDS):
        ax = axs[0, j]
        ax.set_title(f"{s}    /    Training anchors")
        ax.axhline(0, color=ink, lw=1)
        ax.axvline(0.05, color=rust, lw=1, ls="--")
        for k, color, m in [("HP", dark, "o"), ("S", gold, "s"), ("C", teal, "^")]:
            rows = g.query("seed==@s and method==@k")
            for _, r in rows.iterrows():
                x = max(r.object, r.pusher)
                ax.scatter(
                    x,
                    r.action * 1000,
                    marker=m,
                    ec=color,
                    fc="white" if r.block == 1 else color,
                    s={"HP": 120, "C": 42, "S": 78}[k],
                    lw=1.6,
                    zorder=4,
                )
        ax.set_xlim(
            min(-0.01, g[["object", "pusher"]].max(axis=1).min() - 0.01),
            max(0.06, g[["object", "pusher"]].max(axis=1).max() + 0.01),
        )
        ax.set_xlabel("Worst excess state risk")
        if not j:
            ax.set_ylabel("Change in action error  × 1,000")
    fig.legend(
        [
            Line2D([], [], ls="", marker=m, c=c)
            for m, c in [("o", dark), ("s", gold), ("^", teal)]
        ],
        ["Matched H1", "Spectral", "CPA"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.116),
        ncol=3,
    )
    save(
        fig,
        "preservation",
        "Open markers show block 1 and filled markers show block 2. Coincident points can be identical trials. A directional check is also required for CPA.",
    )


def intervals():
    d = df("contrasts").query("visit==2")
    fig, axs = grid(
        "How much of the decision change survives fallback?",
        "Paired changes in physical success, percentage points   /   10,000 crossed resamples of 2 seeds and 128 validation starts.",
        1,
        1,
    )
    fig.subplots_adjust(left=0.32)
    ax = axs[0, 0]
    ax.axvline(0, color=ink, ls="--", lw=0.9)
    labels = [
        "CPA vs same-parent matched H1",
        "CPA proposal vs spectral",
        "CPA proposal vs local H1",
        "CPA policy vs matched policy",
        "CPA policy vs H1",
        "CPA policy vs refreshed CPA",
        "Matched H1 vs local H1",
        "Refreshed CPA vs H1",
    ]
    for i, (_, r) in enumerate(d.iloc[: len(labels)].iterrows()):
        c = teal if i in [3, 4, 5] else dark
        ax.plot([r.lo * 100, r.hi * 100], [i, i], c=c, lw=2)
        ax.scatter(r["mean"] * 100, i, c=c, s=30, zorder=3)
        ax.scatter(
            [r.seed0 * 100, r.seed1 * 100],
            [i - 0.15, i + 0.15],
            marker="|",
            s=55,
            color=rust,
        )
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("Success difference in percentage points")
    save(
        fig,
        "intervals",
        "Lines show descriptive percentile intervals. Orange ticks mark individual seeds. Two development seeds cannot establish superiority.",
    )


if __name__ == "__main__":
    timeline()
    margins()
    outcomes()
    preservation()
    intervals()
