"""Render the action-ranking and control review from archived results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

OUT = Path("docs/mh_peira/action_ranking")
FIG = OUT / "figures"
INK = "#162f45"
BLUE = "#2d579f"
TEAL = "#087a6f"
GOLD = "#b05a23"
MUTED = "#62778a"
NAMES = {
    "A": "SVReg",
    "E": "Early H1",
    "L": "Late H1",
    "C": "Shuffled H1",
    "S": "Slow SVReg",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b5c2ce",
        "axes.axisbelow": True,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.fonttype": "none",
        "svg.hashsalt": "cube-ranking",
    }
)


def frame(title, sub, columns=3):
    fig, ax = plt.subplots(1, columns, figsize=(13, 4.65))
    fig.subplots_adjust(left=0.095, right=0.972, top=0.71, bottom=0.20, wspace=0.43)
    fig.text(0.06, 0.94, title, fontsize=18, weight="bold", va="top")
    fig.text(0.06, 0.844, sub, fontsize=10.3, color=MUTED, va="top")
    for a in ax:
        a.grid(axis="x", color="#e2e8ef")
        a.tick_params(length=0)
    return fig, ax


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / (name + ".png"), dpi=170)
    fig.savefig(FIG / (name + ".svg"), metadata={"Date": None})
    p = FIG / (name + ".svg")
    p.write_text("\n".join(s.rstrip() for s in p.read_text().splitlines()) + "\n")
    plt.close(fig)


def dot(ax, row, y, color, scale=1.0):
    ax.plot(
        np.array([row.lo, row.hi]) * scale,
        [y, y],
        lw=2,
        color=color,
        solid_capstyle="round",
    )
    ax.plot(row["mean"] * scale, y, "o", color=color, ms=5.2)


def coverage(phys):
    fig, (a, b, c) = frame(
        "Can the shared action bank reach the goal?",
        "Confirmation · 32 fresh planning goals · 128 shared candidates per goal · expert replay in a separate reference bank",
    )
    x = phys[phys.split == "test"]
    g = (
        x[x.candidate < 128]
        .groupby(["direction", "task"], as_index=False)
        .agg(
            min_terminal=("terminal_cm", "min"),
        )
    )
    expert = x[x.family == "expert"][["task", "terminal_cm"]]
    for ax, direction in [(a, "lift"), (b, "lower")]:
        d = (
            g[g.direction == direction]
            .merge(expert, on="task")
            .sort_values("min_terminal")
        )
        yy = np.arange(len(d))
        ax.hlines(yy, d.terminal_cm, d.min_terminal, color="#bfccd8", lw=1.2)
        ax.scatter(d.terminal_cm, yy, s=23, color=GOLD, label="Expert replay")
        ax.scatter(d.min_terminal, yy, s=25, color=TEAL, label="Best shared")
        ax.axvline(4, color=INK, ls=":", lw=1.1)
        ax.set(
            yticks=yy[::3],
            yticklabels=d.task.iloc[::3],
            xlabel="Terminal distance (cm)",
            ylabel="Goal ID",
            title=("Lift" if direction == "lift" else "Lower"),
        )
    labels = ["Gaussian", "Coherent", "Train clips", "All shared"]
    families = ["gaussian", "coherent", "train", None]
    for j, (d, co) in enumerate([("lift", BLUE), ("lower", TEAL)]):
        z = x[(x.direction == d) & (x.candidate < 128)]
        values = [
            (
                z[z.family == f].groupby("task").hit.any().sum()
                if f
                else z.groupby("task").hit.any().sum()
            )
            for f in families
        ]
        c.barh(
            np.arange(4) + (0.16 if j == 0 else -0.16),
            values,
            height=0.28,
            color=co,
            label=d.capitalize(),
        )
    c.set(
        yticks=np.arange(4),
        yticklabels=labels,
        xlabel="Goals with a hit (out of 16)",
        xlim=(0, 16.3),
        title="Reached at any step",
    )
    c.invert_yaxis()
    a.legend(
        loc="lower left", bbox_to_anchor=(0, -0.39), ncol=2, frameon=False, fontsize=9
    )
    c.legend(
        loc="lower left", bbox_to_anchor=(0, -0.39), ncol=2, frameon=False, fontsize=9
    )
    save(fig, "01_coverage")


def ranking(d):
    fig, ax = frame(
        "Do the scores favor actions that move the cube toward its goal?",
        "Confirmation · 12 seeds × 32 goals · identical 128 actions per goal · means and paired seed-by-goal 95% intervals",
    )
    keys = ["A", "E", "L", "C", "S"]
    for a, metric, name, unit in zip(
        ax,
        ["rho", "regret_cm", "dynamics_cm"],
        [
            "Score vs physical outcome",
            "Decision regret",
            "Effect of predicted endpoints",
        ],
        [
            "Spearman ρ",
            "Distance beyond best candidate (cm)",
            "Signed distance change (cm)",
        ],
    ):
        a.set_title(name, loc="left", fontsize=12, weight="bold", pad=12)
        z = d[(d.group == "common") & (d.direction == "all") & (d.metric == metric)]
        for i, k in enumerate(keys):
            for off, score, c in [(0.14, "latent", TEAL), (-0.14, "encoded", GOLD)]:
                if metric == "dynamics_cm" and score == "encoded":
                    continue
                dot(a, z[z.contrast == k + "_" + score].iloc[0], 4 - i + off, c)
        a.axvline(0, color=INK, ls=":", lw=1)
        a.set(
            yticks=range(5),
            yticklabels=[NAMES[k] for k in keys[::-1]],
            xlabel=unit,
            ylim=(-0.48, 4.48),
        )
    fig.legend(
        [Line2D([], [], marker="o", c=c, lw=2) for c in [TEAL, GOLD]],
        ["Model-predicted endpoint", "Encoded simulated endpoint"],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.49, 0.017),
    )
    save(fig, "02_ranking")


def performance(d):
    fig, ax = frame(
        "Does a score aimed at cube position improve closed-loop control?",
        "Confirmation · 12 seeds × 32 goals · fixed CEM settings · points and matched seed-by-goal 95% intervals",
    )
    contrast = [
        "L modified - L ordinary",
        "A modified - A ordinary",
        "L - A ordinary",
        "Difference of score effects",
    ]
    labels = [
        "Late H1 score change",
        "SVReg score change",
        "Late H1 vs SVReg",
        "Difference of score changes",
    ]
    for a, metric, title, unit, scale in zip(
        ax,
        ["success", "terminal_cm", "vertical_cm"],
        ["First-hit success", "Final position", "Final height"],
        [
            "Difference (percentage points)",
            "Difference in 3D error (cm)",
            "Difference in height error (cm)",
        ],
        [100.0, 1.0, 1.0],
    ):
        a.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        for j, k in enumerate(contrast):
            for off, dr, c in [
                (0.19, "all", TEAL),
                (0, "lift", BLUE),
                (-0.19, "lower", GOLD),
            ]:
                r = d[
                    (d.direction == dr) & (d.metric == metric) & (d.contrast == k)
                ].iloc[0]
                dot(a, r, 3 - j + off, c, scale)
        a.axvline(0, color=INK, ls=":", lw=1)
        a.set(
            yticks=range(4),
            yticklabels=labels[::-1] if a is ax[0] else [],
            xlabel=unit,
            ylim=(-0.5, 3.5),
        )
    fig.subplots_adjust(left=0.23, wspace=0.32)
    fig.legend(
        [Line2D([], [], marker="o", c=c, lw=2) for c in [TEAL, BLUE, GOLD]],
        ["All 32 goals", "16 lifts", "16 lower targets"],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.59, 0.014),
    )
    save(fig, "03_control")


if __name__ == "__main__":
    coverage(pd.read_csv(OUT / "candidate_physics.csv"))
    ranking(pd.read_csv(OUT / "ranking_stats.csv"))
    performance(pd.read_csv(OUT / "control_stats.csv"))
