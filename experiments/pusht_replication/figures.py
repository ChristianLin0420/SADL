"""Replot archived CSVs without training or access to the test dataset."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap

BASE = Path("docs/mh_peira/gate2a2")
OUT = BASE / "figures"
arms = "AESBC"
labels = ["SVReg", "Early", "Shuffle", "Late", "Full"]
colors = ["#20242A", "#24577E", "#9F653E", "#787E85", "#6E8FA8"]
ink = "#14171A"
bg = "#FAFBFB"
blue = colors[1]
rust = colors[2]
foot = "PushT   /   NVIDIA L20Y   /   10 matched training seeds   /   5,017 updates per endpoint.    Early, shuffled and late H1 use 2,509 active updates."


def layout(title, note, rows=2, cols=3):
    f, ax = plt.subplots(
        rows, cols, figsize=(13, 8 if rows == 2 else 5.8), squeeze=False
    )
    f.subplots_adjust(
        top=0.807,
        bottom=0.15 if rows == 2 else 0.22,
        left=0.07,
        right=0.975,
        hspace=0.57,
        wspace=0.32,
    )
    f.text(0.035, 0.935, title, weight="bold", fontsize=19)
    f.text(0.036, 0.88, note, fontsize=11, color="#414A54")
    return f, ax.flatten()


def finish(f, name, note):
    f.text(
        0.036, 0.033, foot + "\n" + note, color="#434A51", fontsize=9, linespacing=1.45
    )
    for ext in ("png", "svg"):
        p = OUT / (name + "." + ext)
        f.savefig(p, dpi=170, metadata={"Date": None} if ext == "svg" else None)
        if ext == "svg":
            p.write_text(
                "\n".join(line.rstrip() for line in p.read_text().splitlines()) + "\n"
            )
    plt.close(f)


def panel(a, title):
    a.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
    a.grid(axis="y", color="#DEE3E7", lw=0.65)
    a.set_axisbelow(True)
    a.tick_params(length=0, pad=5)


def points(a, t, k, title, ref=None, pct=False):
    panel(a, title)
    if ref is not None:
        a.axhline(ref, color="#999EA3", ls="--", lw=0.9)
    for j, arm in enumerate(arms):
        y = t[t.arm == arm].sort_values("seed")[k].to_numpy()
        a.scatter(
            j + np.linspace(-0.16, 0.16, len(y)),
            y,
            color=colors[j],
            s=21,
            alpha=0.73,
            edgecolor="white",
            lw=0.4,
        )
        a.plot([j - 0.24, j + 0.24], [np.nanmean(y)] * 2, color=ink, lw=2)
    a.set_xticks(range(5), labels)
    a.margins(y=0.15)
    if pct:
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": ink,
            "figure.facecolor": bg,
            "axes.facecolor": bg,
            "axes.spines.left": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#C8D0D6",
            "svg.fonttype": "none",
            "svg.hashsalt": "gate2a2",
        }
    )

    def get(k):
        return pd.read_csv(BASE / (k + ".csv"))

    t = get("endpoints")
    effects = get("paired_seeds")
    stats = get("comparisons")
    f, ax = layout(
        "Does early H1 improve independent pusher readout?",
        "Each point is a matched training seed. Positive values favor early H1. The dotted line marks the required 0.05 reduction in error.",
        1,
    )
    p = effects[effects.metric == "Z_agent_error"]
    limits = min(-0.01, p.gain.min()) - 0.04, max(0.05, p.gain.max()) + 0.04
    for a, ctrl, label in zip(ax, "ASB", ["SVReg", "shuffled early H1", "late H1"]):
        z = p[p.control == ctrl].sort_values("seed")
        row = stats[(stats.control == ctrl) & (stats.metric == "Z_agent_error")].iloc[0]
        a.set_title("Against " + label, loc="left", weight="bold", pad=10)
        a.axvline(0, c=ink, lw=0.9)
        a.axvline(0.05, c="#777F85", ls=":", lw=1.4)
        a.hlines(range(10), 0, z.gain, lw=1, color="#B2BEC7")
        a.scatter(
            z.gain, range(10), color=[blue if x > 0 else rust for x in z.gain], s=30
        )
        a.hlines(11, row.lower, row.upper, lw=2.4, color=ink)
        a.scatter(row["mean"], 11, c=ink, s=37, marker="D")
        a.set_yticks([*range(10), 11], [*z.seed, "Mean"])
        a.set_xlim(*limits)
        a.invert_yaxis()
        a.set_xlabel("Reduction in normalized error")
        a.tick_params(length=0)
    finish(
        f,
        "primary",
        "Each seed averages 24 controlled routes. Diamonds show means with paired 95% seed-bootstrap intervals from 10,000 draws.",
    )
    note = "Each dot is one training seed. Black bars mark means. Axes are scaled independently."
    for name, title, spec, detail in [
        (
            "readout",
            "Which factors remain readable?",
            [
                ("H_agent", "Encoder pusher R²", 0.7),
                ("Z_agent", "Projected pusher R²", 0.7),
                ("Z_agent_error", "Pusher translation error ↓", 1),
                ("H_block", "Encoder block R²", 0.7),
                ("Z_block", "Projected block R²", 0.7),
                ("Z_block_error", "Block translation error ↓", 1),
            ],
            "512 new test clips and 24 controlled routes per factor. A normalized translation error of 1 equals predicting no motion.",
        ),
        (
            "planning",
            "Do the representations support action choices and planning?",
            [
                ("action_preference", "Recorded action preferred ↑", 0.5, True),
                ("fork_assignment", "Rendered pair matched ↑", 0.5, True),
                ("fork_rmse", "Relative change RMSE ↓", 1),
                ("success", "CEM success ↑", 0, True),
                ("xy_error", "XY error (world units) ↓"),
                ("angle_error", "Angle error (rad) ↓"),
            ],
            "512 action swaps, 128 simulator forks and 50 common tasks per model. The planner replans every five primitive actions.",
        ),
        (
            "geometry",
            "How do channel capacity and geometry change?",
            [
                ("energy", "Direct H1 energy ↓"),
                ("Z_rank", "Projected effective rank"),
                ("Z_orientation", "Orientation R²"),
                ("excitation", "Encoder excitation"),
                ("transmission", "Canonical transmission"),
                ("Z_block_jag", "Block path jaggedness ↓"),
            ],
            "Direct energy uses current moments. Capacity uses SNR 9 and transmission ridge .001. Jaggedness excludes undefined paths.",
        ),
    ]:
        f, ax = layout(title, note)
        for a, k in zip(ax, spec):
            points(a, t, *k)
        finish(f, name, detail)
    f, ax = layout(
        "When do the factors become readable?",
        "Each column shows projected validation readout. Thin traces show all ten seeds. Heavy lines show their mean.",
        2,
        5,
    )
    f.subplots_adjust(wspace=0.28)
    v = get("curves")
    for i, k in enumerate(["agent", "block"]):
        for j, arm in enumerate(arms):
            a = ax[i * 5 + j]
            panel(a, labels[j] if i == 0 else "")
            d = v[(v.arm == arm) & (v.pct > 0)].pivot(
                index="pct", columns="seed", values=k
            )
            a.plot(d.index, d.values, c=colors[j], lw=0.8, alpha=0.33)
            a.plot(d.index, d.mean(1), c=colors[j], lw=2.2)
            a.axhline(0.7, c="#85898C", ls=":", lw=0.8)
            a.axvline(50, c="#85898C", ls="--", lw=0.9)
            a.set_xticks([5, 50, 100], ["5%", "50%", "100%"])
            a.set_ylim(-0.09, 1.04)
            a.set_yticks([0, 0.25, 0.5, 0.75, 1])
            if arm in ("A", "B"):
                a.scatter([25], [-0.05], marker="v", color=rust, zorder=3)
                a.text(32, 0.10, "−11.5", color=rust, fontsize=8)
            if j == 0:
                a.set_ylabel(["Pusher R²", "Block R²"][i])
            if i == 1:
                a.set_xlabel("Training")
    finish(
        f,
        "curves",
        "512 validation clips. Dotted line at R² = .70. Triangles mark off-scale readings at 25% in shared seed 4100. Vertical guide at midpoint. Ridge .001.",
    )
    f, ax = layout(
        "Can the model distinguish different pusher positions?",
        "Each cell counts distinct responses to 41 images. Only the pusher moves. Rows are training seeds. Columns are the 24 fixed scenes.",
        2,
        5,
    )
    f.subplots_adjust(bottom=0.21, wspace=0.24, hspace=0.26)
    r = get("routes")
    cmap = LinearSegmentedColormap.from_list("distinct", ["#F3E6D8", "#B4C6D3", blue])
    for i, site in enumerate("HZ"):
        for j, arm in enumerate(arms):
            a = ax[5 * i + j]
            d = r[(r.site == site) & (r.arm == arm) & (r.factor == "agent")].pivot(
                index="seed", columns="scene", values="distinct"
            )
            im = a.imshow(
                d, vmin=1, vmax=41, aspect="auto", cmap=cmap, interpolation="nearest"
            )
            a.set_xticks([])
            a.tick_params(length=0, labelsize=8)
            a.set_yticks(range(10), list(d.index) if j == 0 else [""] * 10)
            if i == 0:
                a.set_title(labels[j], loc="left", weight="bold")
            if j == 0:
                a.set_ylabel(["Encoder", "Projector"][i])
            a.axvline(11.5, c=bg, lw=0.7)
    f.colorbar(
        im,
        cax=f.add_axes([0.35, 0.135, 0.3, 0.016]),
        orientation="horizontal",
        ticks=[1, 11, 21, 31, 41],
    )
    finish(
        f,
        "scenes",
        "Left half of each panel shows horizontal motion and right half shows vertical motion. Distinct vectors can still carry very little positional information.",
    )
    s = get("sensitivity")
    f, ax = layout(
        "How much does the probe influence the conclusion?",
        "Lines show means across the same trained endpoints at each ridge strength. The decision uses a shared validation-selected coefficient.",
        1,
    )
    for a, (group, metric, title) in zip(
        ax,
        [
            ("agent", "error", "Pusher translation error ↓"),
            ("block", "error", "Block translation error ↓"),
            ("orientation", "r2", "Orientation R² ↑"),
        ],
    ):
        panel(a, title)
        sub = s[(s.site == "Z") & (s.group == group)]
        for j, arm in enumerate(arms):
            d = sub[sub.arm == arm].groupby("ridge")[metric].mean()
            a.plot(
                range(3), d.values, color=colors[j], marker="o", lw=1.7, label=labels[j]
            )
        a.axvline(
            [0.001, 1.0, 100.0].index(sub[sub.selected].ridge.iloc[0]),
            color=ink,
            ls=":",
            lw=1,
        )
        a.set_xticks(range(3), [".001", "1", "100"])
        a.set_xlabel("Ridge coefficient")
    f.legend(
        *ax[0].get_legend_handles_labels(),
        loc="upper right",
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    finish(
        f,
        "ridge",
        "Dotted lines mark the validation choices. Results at the other coefficients are sensitivity analyses only.",
    )

    f, ax = layout(
        "What improved within the same training seed?",
        "Early H1 relative to SVReg. Blue bars favor early H1. Brown bars favor SVReg. Each row follows one seed across all three outcomes.",
        1,
    )
    for a, k, title, unit, scale in zip(
        ax,
        ["Z_agent_error", "Z_block_error", "success"],
        ["Pusher translation", "Block translation", "CEM success"],
        [
            "Reduction in normalized error",
            "Reduction in normalized error",
            "Gain in percentage points",
        ],
        [1, 1, 100],
    ):
        d = effects[(effects.control == "A") & (effects.metric == k)].sort_values(
            "seed"
        )
        xs = np.r_[d.gain.values, d.gain.mean()] * scale
        ys = list(range(10)) + [11]
        a.barh(
            ys,
            xs,
            color=[blue if v >= 0 else rust for v in xs[:-1]] + [ink],
            height=0.57,
        )
        a.axvline(0, c=ink, lw=0.8)
        a.set_yticks(ys, [*d.seed, "Mean"])
        a.set_title(title, loc="left", weight="bold", pad=10)
        a.tick_params(length=0, pad=6)
        a.set_xlabel(unit)
        a.invert_yaxis()
        lo, hi = min(0, xs.min()), max(0, xs.max())
        a.set_xlim(lo - 0.22 * (hi - lo), hi + 0.25 * (hi - lo))
        for y, xval in zip(ys, xs):
            lab = f"{xval:+.3f}" if scale == 1 else f"{xval:+.1f}"
            a.annotate(
                lab,
                (xval, y),
                xytext=(4 if xval >= 0 else -4, 0),
                textcoords="offset points",
                ha="left" if xval >= 0 else "right",
                va="center",
                fontsize=8.5,
            )
    finish(
        f,
        "tradeoffs",
        "24 new routes per factor and 50 shared CEM tasks per seed. Block error worsened in eight seeds despite the positive mean gain.",
    )


if __name__ == "__main__":
    main()
