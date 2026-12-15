"""Rebuild all review figures from the archived numerical records."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from experiments.pusht_replication.figures import panel, layout

ROOT = Path("docs/mh_peira/gate2a4")
OUT = ROOT / "figures"
arms = "AEML"
names = ["SVReg", "Early", "Match 1", "Match 2"]
ink, blue, rust, gray, teal = "#20242A", "#24577E", "#9F653E", "#787E85", "#197268"
colors = dict(zip(arms, [ink, blue, teal, rust]))
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#AEB7C0",
        "text.color": ink,
        "font.size": 10,
        "svg.fonttype": "none",
        "svg.hashsalt": "gate2a4",
    }
)


def finish(f, name, note):
    f.text(
        0.036,
        0.021,
        "PushT   /   NVIDIA L20Y   /   10 matched seeds   /   5,017 updates   /   148 clips, 128 simulator forks and 50 CEM tasks per endpoint.\n"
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
    a.set_xticks(range(4), names, fontsize=9)
    a.margins(y=0.12)
    if pct:
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def read(k):
    return pd.read_csv(ROOT / (k + ".csv"))


def effects(p):
    f, ax = layout(
        "Early H1 helps the pusher in five of ten seed pairs",
        "Each bar compares two models trained from the same start. Positive values favor the first method. Diamonds show means without that seed.",
    )
    for j, c in enumerate(["EA", "ML"]):
        for i, (m, title) in enumerate(
            [
                ("Z_agent_error", "Pusher motion"),
                ("Z_block_error", "Block motion"),
                ("fork_assignment", "Action assignment"),
            ]
        ):
            a = ax[j * 3 + i]
            d = p[(p.contrast == c) & (p.metric == m)].sort_values("seed")
            panel(a, ("Early − SVReg" if j == 0 else "Match 1 − 2") + "  ·  " + title)
            a.axhline(0, lw=0.8, color=ink)
            a.bar(
                range(10),
                d.effect,
                color=[blue if v >= 0 else rust for v in d.effect],
                width=0.67,
            )
            a.scatter(
                range(10),
                d.leave_out,
                marker="D",
                s=22,
                color=ink,
                edgecolors="white",
                linewidths=0.65,
                zorder=5,
            )
            a.set_xticks(range(10), [str(x)[2:] for x in d.seed], fontsize=9)
            a.set_ylabel("Gain", fontsize=9)
            if j == 0 and i == 1:
                a.axhline(-0.05, color=rust, ls=":", lw=1.3)
            if i == 2:
                a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if j:
                a.set_xlabel("Training seed 42xx")
    finish(
        f,
        "effects",
        "Motion gain is the reduction in projected displacement error. The dotted line marks the −.05 mean block margin. Match 1 and Match 2 use state for sampling.",
    )


def support():
    hist = read("histograms")
    f, ax = layout(
        "Matching restricts the lag comparison to shared motion sizes",
        "Each curve is the fraction of pairs moving at least the distance on the horizontal axis. Bins are two pixels or two degrees wide.",
        1,
    )
    for a, k, title in zip(
        ax,
        ["pusher_px", "block_px", "angle_deg"],
        [
            "Pusher translation (px)",
            "Block translation (px)",
            "Block rotation (degrees)",
        ],
    ):
        panel(a, title)
        for arm, m, color, label in [
            ("M", 0, teal, "Lag 1, original"),
            ("L", 0, rust, "Lag 2, original"),
            ("M", 1, ink, "Both, matched"),
        ]:
            d = (
                hist[(hist.factor == k) & (hist.arm == arm) & (hist.matched == m)]
                .groupby("left")["count"]
                .sum()
            )
            d = d.reindex(range(0, d.index.max() + 2, 2), fill_value=0)
            a.step(
                d.index,
                d[::-1].cumsum()[::-1] / d.sum(),
                where="post",
                color=color,
                lw=2,
                label=label,
            )
        a.set_yscale("log")
        a.set_ylim(0.001, 1.2)
        a.set_yticks([0.001, 0.01, 0.1, 1], ["0.1%", "1%", "10%", "100%"])
        a.set_xlim(0, {"pusher_px": 200, "block_px": 100, "angle_deg": 100}[k])
    ax[0].legend(frameon=False)
    finish(
        f,
        "matching",
        "Post-match histograms agree exactly across the two arms. Axes crop the far tails. Direction, identity and contact history can still differ.",
    )


def localization(t):
    s = read("sensitivity")
    f, ax = layout(
        "What survives the projection?",
        "Top row shows held-out linear readout at both sites. Below, we vary only the ridge penalty on the projected features.",
    )
    for i, (group, label) in enumerate(
        [("agent", "Pusher XY"), ("block", "Block XY"), ("orientation", "Block angle")]
    ):
        a, b = ax[i], ax[i + 3]
        panel(a, label + "  ·  R²")
        panel(b, label + ("  ·  relative error" if i < 2 else "  ·  R²"))
        for j, arm in enumerate(arms):
            g = t[t.arm == arm]
            h = g["H_" + group].to_numpy()
            z = g["Z_" + group].to_numpy()
            a.plot([j - 0.16, j + 0.16], [h, z], color=colors[arm], alpha=0.38, lw=1)
            a.scatter(
                [j - 0.16], [h.mean()], color=colors[arm], marker="s", s=48, zorder=4
            )
            a.scatter([j + 0.16], [z.mean()], color=colors[arm], s=53, zorder=4)
            v = (
                s[(s.arm == arm) & (s.site == "Z") & (s.group == group)]
                .groupby("ridge")["error" if i < 2 else "r2"]
                .mean()
            )
            b.plot(range(3), v, marker="o", color=colors[arm], label=names[j], lw=1.9)
        a.set_xticks(range(4), names, fontsize=9)
        b.set_xticks(range(3), [".001", "1", "100"])
        b.axvline(0 if i < 2 else 2, color=gray, ls=":", zorder=0)
        b.set_xlabel("Ridge penalty")
    ax[3].legend(
        frameon=False,
        loc="upper left",
        fontsize=8,
        ncol=2,
        bbox_to_anchor=(0.025, 0.98),
    )
    ax[3].set_ylim(top=1.08)
    finish(
        f,
        "sites",
        "Squares denote mean CLS readout and circles denote mean projected readout. Each line above joins one seed. Dotted lines indicate the frozen penalties.",
    )


def trajectories():
    c = read("curves")
    f, ax = layout(
        "Selective loss during training",
        "Validation probes run every 5% of training. Lines show seed medians and shading spans the middle half of seeds.",
    )
    for a, (k, title) in zip(
        ax,
        [
            ("agent", "Projected pusher R²"),
            ("block", "Projected block R²"),
            ("orientation", "Projected orientation R²"),
            ("H_agent", "CLS pusher R²"),
            ("H_block", "CLS block R²"),
            ("rank", "Projected effective rank"),
        ],
    ):
        panel(a, title)
        a.axvline(50, lw=1, color=gray, ls="--")
        if "agent" in k or "block" in k:
            a.axhline(0.7, lw=0.9, color=gray, ls=":")
        for j, arm in enumerate(arms):
            g = c[c.arm == arm].groupby("pct")[k]
            a.fill_between(
                g.median().index.to_numpy(),
                g.quantile(0.25).values,
                g.quantile(0.75).values,
                color=colors[arm],
                alpha=0.09,
            )
            a.plot(g.median(), color=colors[arm], lw=1.8, label=names[j])
        if a in ax[3:]:
            a.set_xlabel("Training completed (%)")
    ax[0].legend(frameon=False, ncol=2, fontsize=8, loc="lower right")
    finish(
        f,
        "trajectories",
        "The dashed line marks the end of H1 updates. Event counts use two successive snapshots at the .70 cutoff, evaluated separately for each seed.",
    )


def planning(t):
    f, ax = layout(
        "Planning on 50 shared tasks per model",
        "Each cell counts successful tasks. The intervals on the right separate uncertainty in the training seed and the task draw.",
        1,
        2,
    )
    a, b = ax
    v = t.pivot(index="seed", columns="arm", values="success")[list(arms)]
    data = np.rint(v.to_numpy() * 50).astype(int)
    panel(a, "CEM successes out of 50")
    a.grid(False)
    a.imshow(data, cmap="Blues", aspect="auto", vmin=0, vmax=max(1, data.max()))
    for idx, n in np.ndenumerate(data):
        a.text(
            idx[1],
            idx[0],
            str(n),
            ha="center",
            va="center",
            color="white" if n > data.max() * 0.6 else ink,
            weight="bold",
        )
    a.set_xticks(range(4), names)
    a.set_yticks(range(10), v.index)
    panel(b, "Success gain (percentage points)")
    b.axvline(0, color=gray, lw=1)
    b.grid(False)
    for k, color, offset, label in [
        ("comparisons", blue, 0.20, "Seeds"),
        ("conditional", teal, 0, "Tasks"),
        ("crossed", rust, -0.20, "Both"),
    ]:
        d = read(k)
        d = d[d.metric == "success"].set_index("contrast").loc[["EA", "ML", "EM", "MA"]]
        y = np.arange(3, -1, -1) + offset
        b.hlines(y, d.lower * 100, d.upper * 100, color=color, lw=2)
        b.scatter(d["mean"] * 100, y, color=color, label=label, s=24)
    b.set_yticks(
        range(3, -1, -1),
        ["Early − SVReg", "Match 1 − 2", "Early − Match 1", "Match 1 − SVReg"],
    )
    b.set_ylim(-0.55, 3.55)
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        frameon=False,
        ncol=3,
        fontsize=9,
    )
    finish(
        f,
        "planning",
        "Intervals show the 2.5th and 97.5th percentiles over 10,000 paired bootstrap draws. Every method used planner seed 42 and five primitive actions per replan.",
    )


def cases():
    v = read("curves")
    f, ax = layout(
        "Where the validation loss events occurred",
        "Curves show projected validation readout for the four SVReg runs with selective pusher loss. Each panel includes the paired early H1 run.",
        2,
        2,
    )
    for a, seed in zip(ax, [4200, 4202, 4203, 4204]):
        panel(a, str(seed))
        a.axhline(0.7, color=gray, lw=1, ls=":")
        a.axvline(50, color=gray, lw=1, ls="--")
        a.set_ylim(-0.05, 1.05)
        for arm, label in [("A", "SVReg"), ("E", "Early")]:
            g = v[(v.arm == arm) & (v.seed == seed)]
            for m, k, style in [("agent", "pusher", "-"), ("block", "block", "--")]:
                a.plot(
                    g.pct,
                    g[m],
                    ls=style,
                    color=colors[arm],
                    lw=2,
                    label=label + " " + k,
                )
        if seed >= 4203:
            a.set_xlabel("Training completed (%)")
    ax[0].legend(ncol=2, fontsize=8, loc="lower right", frameon=False)
    finish(
        f,
        "cases",
        "Selection for this display uses SVReg events. Full comparisons use all ten seeds. The vertical line marks H1 switch-off. The horizontal line marks R² = .70.",
    )


def goals():
    g = read("goal_subsets")
    f, ax = layout(
        "Block pose and task success answer different questions",
        "Early H1 versus SVReg. Positive values favor early H1. Each interval resamples both seeds and tasks. Each split uses all 50 tasks.",
        1,
        3,
    )
    f.subplots_adjust(left=0.14, wspace=0.34)
    for i, (a, m, title, scale) in enumerate(
        zip(
            ax,
            ["success", "xy_error", "angle_error"],
            ["Success gain (pp)", "Position gain (px)", "Angle gain (rad)"],
            [100, 1, 1],
        )
    ):
        panel(a, title)
        d = (
            g[g.metric == m]
            .set_index("subset")
            .loc[["identical", "changed", "within", "outside"]]
        )
        y = [4, 3, 1, 0]
        a.axvline(0, color=gray, lw=1)
        a.hlines(y, d.lower * scale, d.upper * scale, color=blue, lw=2)
        a.scatter(d.gain_EA * scale, y, s=45, color=blue)
        a.set_ylim(-0.6, 4.6)
        a.set_yticks(
            y,
            ["Fixed (6)", "Changed (44)", "Within (18)", "Outside (32)"]
            if i == 0
            else [""] * 4,
        )
    finish(
        f,
        "goals",
        "Exploratory splits by starting block pose relative to the goal. Outside means translation ≥20 px or rotation ≥20°. The two splits overlap. pp = percentage points.",
    )


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    cases()
    goals()
    t = read("endpoints")
    effects(read("paired_seeds"))
    planning(t)
    trajectories()
    localization(t)
    support()
    for key, title, metrics in [
        (
            "diagnostics",
            "Energy and feature geometry",
            [
                ("energy", "H1 energy"),
                ("Z_rank", "Effective rank"),
                ("excitation", "Excitation fraction"),
                ("transmission", "Transmission fraction"),
                ("Z_rho_full", "Goal distance  ·  Spearman ρ"),
                ("Z_inv_gain", "Inverse action  ·  added R²"),
            ],
        ),
        (
            "action",
            "From action choice to block pose",
            [
                ("action_preference", "True action preference"),
                ("fork_assignment", "Simulator assignment"),
                ("fork_rmse", "Relative response RMSE"),
                ("success", "CEM success"),
                ("xy_error", "Block position error (px)"),
                ("angle_error", "Block angle error (rad)"),
            ],
        ),
        (
            "content",
            "Readable position and sensitivity to motion",
            [
                ("Z_rbf_agent", "Nonlinear pusher R²"),
                ("Z_agent_error", "Pusher displacement error"),
                ("Z_agent_jag", "Pusher path jaggedness"),
                ("Z_rbf_block", "Nonlinear block R²"),
                ("Z_block_error", "Block displacement error"),
                ("Z_block_jag", "Block path jaggedness"),
            ],
        ),
    ]:
        f, ax = layout(
            title,
            "Points show individual seeds from 4200 to 4209, left to right within each group. Black bars indicate means across seeds with defined values.",
        )
        for a, (m, label) in zip(ax, metrics):
            pct = m in ["action_preference", "fork_assignment", "success"]
            ref = (
                0.5
                if pct and m != "success"
                else 1
                if m in ["fork_rmse", "Z_agent_error", "Z_block_error"]
                else None
            )
            points(a, t, m, label, pct, ref)
        finish(
            f,
            key,
            dict(
                content="Displacement error 1 matches a static prediction. Jaggedness is undefined on constant paths. Readout and independent movement measure different properties.",
                action="The dashed marks show chance ranking or zero differential response. Block errors use the final environment state. Success comes from the task evaluator.",
                diagnostics="All metrics use the final model. Inverse action gain measures the additional R² from including the next projected state. These are secondary diagnostics.",
            )[key],
        )


if __name__ == "__main__":
    main()
