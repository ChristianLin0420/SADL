"""Build the figures from the archived evidence tables only."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

ROOT = Path("docs/mh_peira/pusht_evidence")
OUT = ROOT / "figures"
bg = "#FAFBFB"
ink = "#14171A"
slate = "#3A6183"
light = "#6E8FA8"
grey = "#787E85"
order = ["A", "B", "E", "C"]
names = ["SVReg", "Late H1", "Early H1", "Full H1"]
colors = [ink, grey, light, slate]
seeds = [3072, 3073, 3074]


def layout(title, subtitle, cols=3, rows=2, height=7.9):
    f, axes = plt.subplots(rows, cols, figsize=(13, height), squeeze=False)
    f.subplots_adjust(
        left=0.07, right=0.974, bottom=0.14, top=0.805, wspace=0.32, hspace=0.56
    )
    f.text(0.035, 0.939, title, weight="bold", fontsize=20)
    f.text(0.036, 0.888, subtitle, color="#414A54", fontsize=11.5)
    return f, axes


def finish(f, name, footer):
    f.text(0.036, 0.032, footer, fontsize=9, color="#434A51", linespacing=1.4)
    for ext in ["png", "svg"]:
        path = OUT / f"{name}.{ext}"
        f.savefig(path, dpi=180, metadata={"Date": None} if ext == "svg" else None)
        if ext == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines())
                + "\n"
            )
    plt.close(f)


def panel(a, title):
    a.set_title(title, loc="left", fontsize=12, weight="bold", pad=9)
    a.grid(axis="y", linewidth=0.65, c="#DDE2E5")
    a.set_axisbelow(True)
    a.tick_params(length=0, pad=5)
    a.margins(x=0.07)


def dots(a, t, k, title, arms=order, labels=names, pct=False, ref=None):
    panel(a, title)
    y = np.array([[t.loc[(m, s), k] for m in arms] for s in seeds])
    x = np.arange(len(arms))
    if ref is not None:
        a.axhline(ref, color=grey, lw=1, ls="--")
    for i, marker in enumerate(["o", "s", "^"]):
        a.plot(x, y[i], marker=marker, markersize=5, alpha=0.7, color=light, lw=0.95)
    a.scatter(x, y.mean(0), marker="_", color=ink, s=315, lw=2.6, zorder=4)
    a.set_xticks(x, labels)
    a.set_xlim(-0.39, len(x) - 0.61)
    a.margins(y=0.14)
    if pct:
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def curves(a, t, k, title, arms=order, labels=names):
    panel(a, title)
    a.axvline(50, c="#ADB5BC", lw=1, ls="--")
    for m, label, c, ls in zip(arms, labels, colors, ["-", ":", "--", "-"]):
        trace = t[(t.method == m) & (t.pct >= 5)].groupby("pct")[k].mean()
        a.plot(trace.index, trace, color=c, lw=2, ls=ls, label=label)
    a.set_xticks([5, 25, 50, 75, 100], ["5%", "25%", "50%", "75%", "100%"])
    a.set_xlabel("Updates completed")
    a.legend(frameon=False, ncol=2, fontsize=8, handlelength=2, loc="best")


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.facecolor": bg,
            "figure.facecolor": bg,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#CED5DC",
            "svg.fonttype": "none",
            "svg.hashsalt": "pusht",
        }
    )
    t = pd.read_csv(ROOT / "endpoints.csv").set_index(["method", "seed"])
    v = pd.read_csv(ROOT / "validation.csv")
    r = pd.read_csv(ROOT / "routes.csv")
    foot = "Connected points show matched seeds  ● 3072    ■ 3073    ▲ 3074.   Black bars show three-seed means.   PushT  ·  512 held-out clips  ·  NVIDIA L20Y"
    f, ax = layout(
        "When does H1 change what the model encodes?",
        "Validation trajectories (left) and held-out readout at the encoder and projector. All models share the same prediction loss and SVReg.",
    )
    for i, k in enumerate(["agent", "block"]):
        label = ["Pusher", "Block"][i]
        curves(ax[i, 0], v, k, f"{label}  /  validation R²")
        for j, site in enumerate(["H", "Z"]):
            dots(
                ax[i, j + 1],
                t,
                site + "_" + k,
                label + "  /  " + ["encoder", "projector"][j] + " R²",
            )
            ax[i, j + 1].set_ylim(min(0.57, ax[i, j + 1].get_ylim()[0]), 1.01)
    finish(
        f,
        "timing",
        foot
        + "\nCurves show seed means every 5% after initialization. The vertical rule marks halfway. Early and late H1 each use 2,509 of 5,017 updates.",
    )
    f, ax = layout(
        "Can the model see the pusher move?",
        "Each cell counts distinct outputs across 41 different images of the same scene. White marks an exact failure to distinguish any pose.",
        2,
        1,
        6.6,
    )
    cmap = LinearSegmentedColormap.from_list(
        "sensitivity", ["#FAFBFB", "#ADC1D2", slate, "#183B5A"]
    )
    for a, site in zip(ax[0], ["H", "Z"]):
        rows = r[(r.site == site) & (r.factor == "agent")].pivot(
            index=["seed", "method"], columns="scene", values="distinct"
        )
        z = np.array([rows.loc[(s, m)].values for s in seeds for m in order])
        im = a.imshow(
            z, cmap=cmap, aspect="auto", vmin=1, vmax=41, interpolation="nearest"
        )
        for y in (3.5, 7.5):
            a.axhline(y, c=bg, lw=2)
        a.axvline(11.5, c=bg, lw=1)
        a.set_yticks(
            range(12), [f"{s}   {n}" for s in seeds for n in names], fontsize=8
        )
        a.set_xticks([5.5, 17.5], ["Horizontal motion", "Vertical motion"])
        a.tick_params(length=0)
        a.set_title(
            "Encoder CLS" if site == "H" else "Projected latent",
            loc="left",
            weight="bold",
        )
    f.subplots_adjust(left=0.115, bottom=0.23, wspace=0.31)
    f.colorbar(
        im,
        cax=f.add_axes([0.355, 0.125, 0.35, 0.022]),
        orientation="horizontal",
        ticks=[1, 11, 21, 31, 41],
    )
    finish(
        f,
        "scenes",
        "PushT  ·  24 deterministic scenes per seed  ·  fixed block and goal  ·  3 seeds  ·  FP32 inference on L20Y\nExact counts depend on floating-point precision. A distinct output can still carry negligible position information. See routes.csv for normalized spread and error.",
    )
    f, ax = layout(
        "Does extra information improve prediction and control?",
        "The first row tests action choices. The second measures displacement, latent calibration and actual goal attainment.",
    )
    for a, (k, title, pct, ref) in zip(
        ax.flat,
        [
            ("action_preference", "Recorded action preferred ↑", True, 0.5),
            ("fork_assignment", "Correct simulator pairing ↑", True, 0.5),
            ("fork_cosine", "Latent change cosine ↑", False, None),
            (
                "action_displacement_error",
                "Pusher error (world units) ↓",
                False,
                t.action_displacement_hold.mean(),
            ),
            ("fork_relative_rmse", "Relative latent RMSE ↓", False, 1),
            ("success5", "CEM success ↑", True, 0),
        ],
    ):
        dots(a, t, k, title, pct=pct, ref=ref)
    finish(
        f,
        "control",
        foot
        + "\n128 paired simulator forks. Dashed lines indicate chance, no change or zero success. CEM uses 50 shared tasks per seed and replans every five primitive actions.",
    )
    f, ax = layout(
        "Representation quality depends on the measurement",
        "H1 energy describes adjacent frames. Excitation and transmission measure different parts of the encoder-to-projector path.",
    )
    t["quality"] = -t.energy
    for a, (k, title) in zip(
        ax.flat,
        [
            ("quality", "Negative H1 energy"),
            ("excitation", "CLS excitation fraction"),
            ("transmission", "Transmission fraction"),
            ("Z_rank", "Effective rank"),
            ("block_rho", "Block distance correlation"),
            ("Z_block_jag", "Block jaggedness ↓"),
        ],
    ):
        dots(a, t, k, title)
    finish(
        f,
        "geometry",
        foot
        + "\nHigher jaggedness means rougher paths on 24 controlled block translations. Capacity fractions use SNR 9 and transmission ridge 0.001. No SADL corrective loss.",
    )
    f, ax = layout(
        "A separate four-coordinate stress test",
        "Four projected coordinates repeated to 192. This also changes the regularizer spectrum. No planner was run on these models.",
    )
    arms = ["SA", "SB", "SC"]
    labels = ["SVReg", "Late H1", "Full H1"]
    for i, k in enumerate(["agent", "block"]):
        label = ["Pusher", "Block"][i]
        curves(ax[i, 0], v, k, f"{label}  /  validation R²", arms, labels)
        dots(ax[i, 1], t, "Z_" + k, label + "  /  held-out R²", arms, labels, ref=0.7)
    dots(
        ax[0, 2],
        t,
        "action_preference",
        "Recorded action preferred ↑",
        arms,
        labels,
        True,
        0.5,
    )
    dots(
        ax[1, 2],
        t,
        "fork_assignment",
        "Correct simulator pairing ↑",
        arms,
        labels,
        True,
        0.5,
    )
    finish(
        f,
        "stress",
        foot
        + "\nCurves show validation means. Dashed lines mark the halfway switch, the 0.70 eligibility convention or 50% chance. Simulator pairing uses 128 forks.",
    )

    f, ax = layout(
        "When does the block become hard to read?",
        "Four-coordinate stress test. Each column follows one training seed. The matched branches share every update through halfway.",
    )
    for j, seed in enumerate(seeds):
        for i, k in enumerate(["block", "agent"]):
            a = ax[i, j]
            panel(a, f"{seed}   /   {'Block' if i == 0 else 'Pusher'} validation R²")
            a.axvline(50, c="#A7B2B9", ls="--", lw=1)
            a.axhline(0.7, c="#A7B2B9", ls="--", lw=1)
            for m, label, col, ls in zip(
                arms, labels, [ink, light, slate], ["-", ":", "--"]
            ):
                sub = v[(v.method == m) & (v.seed == seed) & (v.pct >= 5)]
                a.plot(sub.pct, sub[k], label=label, c=col, ls=ls, lw=2.2)
            a.set_ylim(
                min(0.45, v.loc[(v.method.isin(arms)) & (v.pct >= 5), k].min() - 0.03),
                1.02,
            )
            a.set_xticks([5, 25, 50, 75, 100], ["5%", "25%", "50%", "75%", "100%"])
            if i == 1:
                a.set_xlabel("Updates completed")
    handles, labels2 = ax[0, 0].get_legend_handles_labels()
    f.legend(
        handles,
        labels2,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.99),
        frameon=False,
        ncol=3,
    )
    finish(
        f,
        "competition",
        "PushT  ·  512 validation clips per checkpoint  ·  NVIDIA L20Y  ·  equal training budget\nVertical guide marks the intervention. Horizontal guide marks the 0.70 convention. This exploratory analysis examines loss after the intervention.",
    )
    f, ax = layout(
        "What does negative H1 energy track?",
        "Each trace follows one model from 50% to 100% of training. Open circles mark the midpoint. Solid points mark the endpoint.",
        3,
        1,
        5.9,
    )
    for a, k, title in zip(
        ax[0],
        ["rank", "agent", "block"],
        ["Effective rank (log scale)", "Pusher R²", "Block R²"],
    ):
        panel(a, title)
        for m, label, col, ls in zip(order, names, colors, ["-", ":", "--", "-"]):
            for seed in seeds:
                d = v[(v.method == m) & (v.seed == seed) & (v.pct >= 50)]
                x, y = -d.energy.to_numpy(), d[k].to_numpy()
                a.plot(
                    x,
                    y,
                    color=col,
                    alpha=0.75,
                    ls=ls,
                    lw=1.3,
                    label=label if seed == seeds[0] else None,
                )
                a.scatter(x[0], y[0], s=24, facecolor=bg, edgecolor=col)
                a.scatter(x[-1], y[-1], s=24, color=col)
        a.set_xlabel("Negative energy (symmetric log scale)")
        a.set_xscale("symlog", linthresh=10)
        if k == "rank":
            a.set_yscale("log")
            a.set_yticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"])
    f.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.99),
        frameon=False,
        ncol=4,
    )
    f.subplots_adjust(bottom=0.22)
    finish(
        f,
        "energy",
        "PushT  ·  projected features  ·  3 training seeds per schedule  ·  512 validation clips at each of 11 checkpoints  ·  NVIDIA L20Y\nEnergy is recomputed with current moments and ridge 0.1. Overlapping points and shared training history preclude independent-sample inference.",
    )

    f, ax = layout(
        "How much does the linear probe change the result?",
        "Early H1, seed 3074. The same frozen predictions are decoded at three ridge strengths. The first setting was fixed before training.",
        3,
        1,
        5.8,
    )
    rd = pd.read_csv(ROOT / "robustness.csv")
    d = rd[(rd.method == "E") & (rd.seed == 3074)].sort_values("ridge")
    for a, k, title in zip(
        ax[0],
        ["block", "orientation", "worst_share"],
        ["Block position R²", "Orientation R²", "Worst episode share of block SSE"],
    ):
        panel(a, title)
        a.plot(range(3), d[k], marker="o", color=slate, lw=2)
        a.set_xticks(range(3), ["0.001", "1", "100"])
        a.set_xlabel("Ridge coefficient")
        a.margins(x=0.16, y=0.25)
        for j, y in enumerate(d[k]):
            a.annotate(
                f"{y:.3f}",
                (j, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
            )
        if k == "worst_share":
            a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if k == "orientation":
            a.axhline(0, color=grey, lw=0.9, ls="--")
    f.subplots_adjust(bottom=0.24)
    finish(
        f,
        "ridge",
        "PushT  ·  one selected failure case  ·  1,024 training and 512 held-out clips  ·  all episodes retained  ·  NVIDIA L20Y\nSSE is the sum of squared errors in block coordinates. Orientation averages sine and cosine R². This sensitivity analysis does not select a new probe.",
    )


if __name__ == "__main__":
    main()
