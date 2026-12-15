"""Rebuild all review figures from the archived numerical records."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from experiments.pusht_replication.figures import panel, layout

ROOT = Path("docs/mh_peira/gate2a3")
OUT = ROOT / "figures"
arms = "ASWCDE"
names = ["SVReg", "Cross", "Within", "Full", "Taper", "Early"]
ink, blue, rust, gray, teal = "#20242A", "#24577E", "#9F653E", "#787E85", "#197268"
colors = dict(zip(arms, [ink, "#9B8C82", rust, gray, teal, blue]))
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#AEB7C0",
        "text.color": ink,
        "font.size": 10,
        "svg.fonttype": "none",
        "svg.hashsalt": "gate2a3",
    }
)


def finish(f, name, note):
    f.text(
        0.036,
        0.021,
        "PushT   /   NVIDIA L20Y   /   10 matched seeds   /   5,017 updates   /   512 clips, 128 simulator forks and 50 CEM tasks per endpoint.\n"
        + note,
        color="#434A51",
        fontsize=9,
        linespacing=1.45,
    )
    for ext in ["png", "svg"]:
        p = OUT / (name + "." + ext)
        f.savefig(p, dpi=160, metadata={"Date": None} if ext == "svg" else None)
        if ext == "svg":
            p.write_text(
                "\n".join(line.rstrip() for line in p.read_text().splitlines()) + "\n"
            )
    plt.close(f)


def points(a, t, k, title, pct=False, ref=None):
    panel(a, title)
    if ref is not None:
        a.axhline(ref, ls="--", color=gray, lw=1)
    for j, arm in enumerate(arms):
        v = t[t.arm == arm].sort_values("seed")[k].to_numpy()
        a.scatter(
            j + np.linspace(-0.2, 0.2, len(v)),
            v,
            s=22,
            color=colors[arm],
            alpha=0.8,
            edgecolor="white",
            lw=0.4,
        )
        a.plot([j - 0.28, j + 0.28], [np.nanmean(v)] * 2, lw=2.1, color=ink)
    a.set_xticks(range(6), names, fontsize=9)
    a.margins(y=0.12)
    if pct:
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def effects(t, p, c):
    f, ax = layout(
        "Adjacent pairing helps pusher motion across all ten seeds",
        "Positive effects favor the first method. The block response varies sharply across seeds, especially 4100 and 4109.",
    )
    for a, metric, title in zip(
        ax[:3],
        ["Z_agent_error", "Z_block_error", "fork_assignment"],
        [
            "A    Pusher error reduction",
            "B    Block error reduction",
            "C    Assignment gain",
        ],
    ):
        panel(a, title)
        a.axvline(0, color=gray, lw=1)
        pairs = ["EW", "EA", "ES", "EC", "DE", "DA"]
        for i, k in enumerate(pairs):
            vals = p.query("contrast==@k and metric==@metric").effect
            r = c.query("contrast==@k and metric==@metric").iloc[0]
            col = blue if k[0] == "E" else teal
            a.scatter(
                vals, i + np.linspace(-0.14, 0.14, 10), s=14, color=col, alpha=0.46
            )
            a.plot([r.lower, r.upper], [i, i], color=col, lw=2)
            a.scatter(
                r["mean"],
                i,
                s=41,
                marker="D",
                color=col,
                edgecolor="white",
                lw=0.6,
                zorder=5,
            )
        a.set_yticks(
            range(6), ["E vs W", "E vs A", "E vs S", "E vs C", "D vs E", "D vs A"]
        )
        a.invert_yaxis()
    for a, k, title in zip(
        ax[3:5], ["EA", "DE"], ["D    Early vs SVReg", "E    Taper vs early"]
    ):
        panel(a, title)
        a.axhline(0, color=gray, lw=1)
        a.axvline(0, color=gray, lw=1)
        u = p.query("contrast==@k").pivot(
            index="seed", columns="metric", values="effect"
        )
        for i, r in u.iterrows():
            x, y = r.Z_agent_error, r.Z_block_error
            a.scatter(x, y, color=rust if y < 0 else blue, s=38)
            if i in [4100, 4105, 4109]:
                a.annotate(
                    str(i),
                    (x, y),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=9,
                )
        a.set_xlabel("Pusher error reduction")
        a.set_ylabel("Block error reduction")
        a.margins(x=0.2, y=0.18)
    a = ax[5]
    panel(a, "F    Omit one seed at a time")
    a.axhline(-0.05, color=rust, ls="--", label="Protection limit")
    for k in ["EA", "DA"]:
        u = p.query('contrast==@k and metric=="Z_block_error"')
        a.plot(
            u.seed - 4100,
            u.leave_out,
            "o-",
            color=colors[k[0]],
            label=k[0] + " vs A",
            ms=4,
        )
    a.set_xticks([0, 2, 4, 6, 8, 9])
    a.set_xlabel("Omitted seed minus 4100")
    a.set_ylabel("Block error reduction")
    a.legend(frameon=False, ncol=1, fontsize=8, loc="upper left")
    a.set_ylim(-0.075, 0.17)
    finish(
        f,
        "effects",
        "E early, W within clip, A SVReg, S cross episode, C continuous, D taper. Diamonds show means and bars show paired 95% bootstrap intervals.",
    )


def planning(table):
    f = plt.figure(figsize=(13, 7.5))
    f.text(
        0.037,
        0.925,
        "Early H1 solved 87 of 500 trials, compared with 23 for SVReg",
        fontsize=19,
        weight="bold",
    )
    f.text(
        0.038,
        0.87,
        "The same 50 PushT tasks were used for every model. Early H1 gained 13 successes each over SVReg in seeds 4105 and 4109.",
        fontsize=11,
        color="#414A54",
    )
    a = f.add_axes([0.074, 0.21, 0.39, 0.57])
    counts = (
        table("planner").groupby(["seed", "arm"]).success.sum().unstack()[list(arms)]
    )
    from matplotlib.colors import LinearSegmentedColormap

    a.imshow(
        counts.to_numpy(),
        cmap=LinearSegmentedColormap.from_list("paper", ["#f4f6f8", "#9dbacc", blue]),
        aspect="auto",
        vmin=0,
        vmax=18,
    )
    a.set_xticks(range(6), names, fontsize=10)
    a.set_yticks(range(10), counts.index)
    a.set_xticks(np.arange(-0.5, 6), minor=True)
    a.set_yticks(np.arange(-0.5, 10), minor=True)
    a.tick_params(which="both", length=0, pad=6)
    a.grid(which="minor", color="white", lw=2)
    a.set_title(
        "A    Successful tasks out of 50 by training seed",
        fontsize=12,
        weight="bold",
        loc="left",
        pad=14,
    )
    for i, row in enumerate(counts.to_numpy()):
        for j, n in enumerate(row):
            a.text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                color="white" if n >= 13 else ink,
                fontsize=10,
                weight="bold" if n == row.max() else "normal",
            )
    for j, n in enumerate(counts.sum()):
        a.text(
            j,
            10.58,
            f"{n / 5:.1f}%",
            ha="center",
            fontsize=10,
            weight="bold",
            color=colors[arms[j]],
        )
    b = f.add_axes([0.60, 0.21, 0.365, 0.57])
    panel(b, "B    Success rate difference in percentage points")
    b.axvline(0, ls="--", lw=1, color=gray)
    cs = ["EA", "EW", "ES", "EC", "DE"]
    for j, (k, label, col) in enumerate(
        [
            ("comparisons", "Seeds", blue),
            ("conditional", "Tasks", rust),
            ("crossed", "Both", teal),
        ]
    ):
        data = table(k).query('metric=="success"').set_index("contrast").loc[cs] * 100
        y = np.arange(5) + (j - 1) * 0.18
        b.hlines(y, data.lower, data.upper, lw=2, color=col)
        b.scatter(
            data["mean"],
            y,
            s=36,
            label=label,
            color=col,
            marker=["o", "s", "D"][j],
            edgecolor="white",
            lw=0.7,
            zorder=5,
        )
    b.set_yticks(
        range(5),
        [
            "Early vs SVReg",
            "Early vs within",
            "Early vs cross",
            "Early vs full",
            "Taper vs early",
        ],
    )
    b.set_ylim(4.5, -0.7)
    b.set_xlim(-11, 24)
    b.set_xticks(np.arange(-10, 25, 5))
    b.legend(
        ncol=3,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1, -0.204),
        fontsize=10,
    )
    finish(
        f,
        "planning",
        "Bold counts mark row maxima. Percentage-point intervals use 10,000 paired draws. Resampling both seeds and tasks is exploratory.",
    )


def main():
    OUT.mkdir(exist_ok=True)

    def table(k):
        return pd.read_csv(ROOT / (k + ".csv"))

    planning(table)
    t = table("endpoints")
    effects(t, table("paired_seeds"), table("comparisons"))
    for name, title, note, items in [
        (
            "geometry",
            "Continuous H1 expands rank, early H1 tracks goal distance better",
            "The same frozen models are compared on geometry, independent displacements and action information.",
            [
                ("Z_rank", "A    Effective rank"),
                ("excitation", "B    Encoder excitation"),
                ("transmission", "C    Canonical transmission"),
                ("Z_rho_full", "D    Goal distance ρ"),
                ("Z_rho_near_agent", "E    Pusher ρ at similar block XY"),
                ("Z_inv_gain", "F    Inverse action ΔR²"),
            ],
        ),
        (
            "control",
            "Action discrimination and closed-loop planning",
            "True-action preference and simulator assignment give half credit for ties. Success is measured separately with closed-loop CEM.",
            [
                ("action_preference", "A    True action preference", True, 0.5),
                ("fork_assignment", "B    Simulator assignment", True, 0.5),
                ("fork_rmse", "C    Relative fork RMSE", False, 1),
                ("success", "D    Success in 50 tasks", True),
                ("xy_error", "E    Final position error · px"),
                ("angle_error", "F    Final angle error · rad"),
            ],
        ),
        (
            "content",
            "Position readout can conceal weak responses to motion",
            "The first row uses natural clips. The second uses independent motions with a fixed background and a stationary second body.",
            [
                ("Z_agent", "A    Pusher R²"),
                ("Z_block", "B    Block R²"),
                ("Z_orientation", "C    Orientation R²"),
                ("Z_agent_error", "D    Pusher error", False, 1),
                ("Z_block_error", "E    Block error", False, 1),
                ("Z_agent_flat", "F    Constant pusher routes / 24"),
            ],
        ),
    ]:
        f, ax = layout(title, note)
        for a, args in zip(ax, items):
            points(a, t, *args)
        finish(
            f,
            name,
            "Dots show individual seeds and horizontal bars show means. Cross and Within shuffle the early pairs. Full applies H1 throughout training.",
        )
    f, ax = layout(
        "The shuffle preserves the frames and changes the motion",
        "Signed lag counts use every active training pair. Displacement histograms use the monitored batches from those same runs.",
        rows=1,
    )
    a = ax[0]
    panel(a, "A    Partner lag · sampled intervals")
    for arm, lab in [("E", "Early"), ("W", "Within")]:
        d = table("lags").query("arm==@arm").groupby("lag")["count"].sum()
        a.bar(d.index, d / d.sum(), color=colors[arm], label=lab)
    a.legend(frameon=False)
    a.set_xticks(range(-3, 6))
    a.yaxis.set_major_formatter(PercentFormatter(1))
    for a, k, label in zip(
        ax[1:],
        ["agent", "block"],
        ["B    Pusher displacement · px", "C    Block displacement · px"],
    ):
        panel(a, label)
        for arm, lab in [("E", "Early"), ("W", "Within"), ("S", "Cross")]:
            d = (
                table("displacements")
                .query("arm==@arm and factor==@k")
                .groupby("left")["count"]
                .sum()
            )
            a.plot(range(len(d)), d / d.sum(), "o-", color=colors[arm], label=lab, ms=4)
        a.set_xticks(range(len(d)), d.index, rotation=35)
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.legend(frameon=False)
    finish(
        f,
        "lags",
        "Each bin is labeled by its lower edge. The last bin ends at 800 px. Cross-episode pairs have no temporal lag within a trajectory.",
    )
    f, ax = layout(
        "Which conclusions depend on the probe?",
        "Top row compares controlled motion at two readout sites. Bottom row varies ridge strength on the same held-out episodes.",
    )
    for a, k, title in zip(
        ax[:3],
        ["EA", "EW", "DE"],
        ["A    Early vs SVReg", "B    Early vs within clip", "C    Taper vs early"],
    ):
        panel(a, title)
        p = (
            table("paired_seeds")
            .query("contrast==@k")
            .pivot(index="seed", columns="metric", values="effect")
        )
        a.axhline(0, color=gray, lw=1)
        for i, row in p.iterrows():
            a.plot(
                [0, 1],
                [row.H_block_error, row.Z_block_error],
                color=rust if i == 4109 else (blue if i == 4100 else gray),
                alpha=0.83,
                marker="o",
                ms=4,
                lw=1.4,
            )
        a.set_xticks([0, 1], ["CLS", "Projector"])
        a.set_ylabel("Block error reduction")
        a.set_xlim(-0.25, 1.25)
    s = table("sensitivity")
    for a, group, m, title in zip(
        ax[3:],
        ["agent", "block", "orientation"],
        ["error", "error", "r2"],
        ["D    Pusher error", "E    Block error", "F    Orientation R²"],
    ):
        panel(a, title)
        for arm in "ASCWDE":
            d = (
                s.query('arm==@arm and site=="Z" and group==@group')
                .groupby("ridge")[m]
                .mean()
            )
            a.plot(range(3), d, "o-", color=colors[arm], label=arm, ms=4)
        a.set_xticks(range(3), [".001", "1", "100"])
        a.set_xlabel("Ridge penalty")
        a.legend(
            frameon=False,
            ncol=5,
            loc="upper center",
            fontsize=8,
            handlelength=1,
            columnspacing=1,
        )
        a.set_ylim(top=a.get_ylim()[1] + 0.25 * np.ptp(a.get_ylim()))
    finish(
        f,
        "readout",
        "Top row highlights 4100 in blue and 4109 in brown. Bottom row shows projector means. The primary penalties are .001 for position and 100 for angle.",
    )
    f, ax = layout(
        "What the average conceals",
        "A difficult baseline, weak pusher motion and a validation outlier illustrate three different ways to misread the average.",
    )
    h = table("curves")
    routes = table("routes")
    for j, (seed, group, desc) in enumerate(
        [
            (4100, "block", "Broad SVReg failure"),
            (4107, "agent", "Weak pusher response"),
            (4109, "block", "Probe sensitivity"),
        ]
    ):
        a = ax[j]
        panel(a, str(seed) + "    " + desc)
        a.axhline(0.7, color=gray, lw=0.9, ls="--")
        a.set_ylabel("Validation " + ("pusher" if j == 1 else "block") + " R²")
        for arm in "ADE":
            line = h.query("arm==@arm and seed==@seed")
            a.plot(line.pct, line[group], color=colors[arm], lw=1.7, label=arm)
        a.set_xlabel("Training completed (%)")
        a.set_xticks([0, 25, 50, 75, 100])
        a.set_ylim(-0.1, 1.03)
        a.legend(ncol=3, fontsize=8, loc="lower right", frameon=False)
        b = ax[j + 3]
        panel(b, "Pusher motion error" if j == 1 else "Block motion error")
        for pos, arm in enumerate("ADE"):
            r = routes.query(
                'arm==@arm and seed==@seed and factor==@group and site=="Z"'
            )
            b.scatter(
                pos + np.linspace(-0.21, 0.21, len(r)),
                r.relative_error,
                color=colors[arm],
                alpha=0.68,
                s=12,
            )
            b.hlines(r.relative_error.mean(), pos - 0.28, pos + 0.28, color=ink, lw=2)
        b.axhline(1, color=gray, ls="--", lw=0.9)
        b.set_xticks(range(3), ["SVReg", "Taper", "Early"])
        b.set_ylabel("Relative error")
        b.set_ylim(0, 1.05 * max(1, b.get_ylim()[1]))
    finish(
        f,
        "cases",
        "Projected features. Dashes mark R² of .7 above and zero-motion error below. Dots show 24 scenes per checkpoint and bars show means.",
    )
    f, ax = layout(
        "When does motion information emerge?",
        "Validation snapshots every 5% of training. Early H1 stops near the midpoint and the taper spans approximately 30–70%.",
    )
    h = table("curves")
    for a, k, title in zip(
        ax,
        ["agent", "block", "energy", "H_agent", "H_block", "rank"],
        [
            "A    Projected pusher R²",
            "B    Projected block R²",
            "C    Negative H1 energy · symlog",
            "D    CLS pusher R²",
            "E    CLS block R²",
            "F    Projected effective rank",
        ],
    ):
        panel(a, title)
        a.axvspan(30, 70, color="#F1F4F6", zorder=-2)
        a.axvline(50, color=gray, ls="--", lw=0.8)
        for arm in arms:
            d = h.query("arm==@arm").groupby("pct")[k].median()
            if arm in "AE":
                band = (
                    h.query("arm==@arm")
                    .groupby("pct")[k]
                    .quantile([0.25, 0.75])
                    .unstack()
                )
                if k == "energy":
                    band = -band
                a.fill_between(
                    d.index.to_numpy(),
                    band[0.25].values,
                    band[0.75].values,
                    alpha=0.12,
                    color=colors[arm],
                    lw=0,
                )
            a.plot(
                d.index,
                -d if k == "energy" else d,
                label=arm,
                color=colors[arm],
                lw=2 if arm == "E" else 1.4,
            )
        a.set_xlabel("Training completed (%)")
        a.set_xticks([0, 25, 50, 75, 100])
        if k == "energy":
            a.set_yscale("symlog", linthresh=10)
        if k == "rank":
            a.legend(frameon=False, ncol=2, fontsize=8)
    finish(
        f,
        "timing",
        "Medians and interquartile bands for A and E. A SVReg, S cross episode, W within clip, C continuous, D taper, E early. Energy uses correctly paired validation clips for every model.",
    )


if __name__ == "__main__":
    main()
