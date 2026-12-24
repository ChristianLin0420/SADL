"""PushT measured outcomes. Labels and units on every panel."""

from .analysis import A, D, METHODS
from .replay import reconstruct
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Polygon, Circle

ink = "#182d40"
gray = "#718394"
line = "#d7dfe5"
dark = "#132d41"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": gray,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
O = A / "figures"
O.mkdir(exist_ok=True)
names = ["A", "E", "H1", "Spectral", "CPA"]
x = np.arange(5)


def frame(title, h=4.7):
    f, ax = plt.subplots(1, 2, figsize=(10.6, h))
    f.subplots_adjust(left=0.088, right=0.98, top=0.74, bottom=0.207, wspace=0.32)
    f.text(0.015, 0.9, title, size=15, weight="bold")
    for a in ax:
        a.set_axisbelow(True)
        a.grid(axis="y", color=line, lw=0.7)
        a.yaxis.set_major_locator(MaxNLocator(6))
    return f, ax


def save(f, name, note):
    f.text(0.015, 0.022, note, color="#43596c", fontsize=9)
    for ext in ["png", "pdf", "svg"]:
        f.savefig(O / (name + "." + ext), dpi=175, bbox_inches="tight", pad_inches=0.13)
    plt.close(f)


def results():
    s = pd.read_csv(A / "seeds.csv")

    def table(field, key):
        return s[s.rule == key].pivot(index="seed", columns="method", values=field)[
            METHODS
        ]

    f, (a, b) = frame("A shared change in action selection drives most of the gain")
    for i, (key, short, mark, col) in enumerate(
        [
            ("random", "Random / native", "x", gray),
            ("native", "Goal / native", "o", gray),
            ("constant", "Goal / constant", "s", ink),
            ("switch", "Goal / switch", "D", ink),
        ]
    ):
        for ax, metric in [(a, "success"), (b, "pose")]:
            vals = 100 * table(metric, key)
            ax.errorbar(
                x + (i - 1.5) * 0.183,
                vals.mean(),
                yerr=vals.std(),
                color=col,
                capsize=2.7,
                fmt=mark,
                ms=5,
                label=short,
                mfc="white" if key in ("native", "constant") else col,
            )
    for ax, title in [
        (a, "A    Joint terminal success"),
        (b, "B    Block position and orientation"),
    ]:
        ax.set(
            xticks=x,
            xticklabels=names,
            ylim=(0, 72),
            ylabel="Hit rate (%)",
            title=title,
        )
    f.legend(
        *a.get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.53, 0.886),
    )
    save(
        f,
        "performance",
        "10 paired seeds, mean ±1 SD   /   256 starts × 32 candidates per bank   /   same frozen encoders and simulator outcomes",
    )
    ci = (
        pd.read_csv(A / "intervals.csv")
        .query('metric=="success"')
        .set_index("contrast")
    )
    f, (a, b) = frame(
        "Switching improves each encoder. CPA’s added benefit is uncertain."
    )
    f.subplots_adjust(left=0.13, wspace=0.48)
    for ax, keys, labs, title in [
        (
            a,
            [m + ".switch - " + m + ".constant" for m in METHODS],
            names,
            "A    Switch minus constant",
        ),
        (
            b,
            [
                "CPA.switch - " + m + ".switch"
                for m in ["H1", "spectral", "A", "E", "actions", "rgb"]
            ],
            ["H1", "Spectral", "A", "E", "Actions", "RGB"],
            "B    CPA minus reference, both switched",
        ),
    ]:
        data = ci.loc[keys] * 100
        ax.grid(False)
        ax.grid(axis="x", color=line)
        ax.axvline(0, ls=":", lw=1.1, c=ink)
        ax.errorbar(
            data["mean"],
            np.arange(len(keys)),
            xerr=data.hi - data["mean"],
            fmt="o",
            ms=6,
            color=ink,
            capsize=3,
        )
        ax.set(
            yticks=np.arange(len(keys)),
            yticklabels=labs,
            title=title,
            xlabel="Joint success difference (percentage points)",
        )
        ax.set_ylim(len(keys) - 0.45, -0.6)
    save(
        f,
        "effects",
        "95% simultaneous intervals   /   229 contrasts   /   10,000 paired crossed draws over ten seeds and 256 common starts",
    )
    f, (a, b) = frame(
        "Idle choices account for much of the conditional gate’s advantage"
    )
    t = (
        pd.read_csv(A / "ablation.csv")
        .groupby("method")
        .mean(numeric_only=True)
        .loc[METHODS]
        * 100
    )
    a.bar(x, t.from_idle, color=ink, width=0.62, label="Constant chose idle")
    a.bar(
        x,
        t.from_others,
        bottom=t.from_idle,
        color="#a8b7c3",
        width=0.62,
        label="Constant chose motion",
    )
    a.set(
        ylabel="Success difference (pp)",
        title="A    Switch gain by original choice",
        xticks=x,
        xticklabels=names,
        ylim=(0, 8.5),
    )
    for k, l, c, shift in [
        ("nonidle_ct", "Constant", gray, -0.16),
        ("nonidle_sw", "Switch", ink, 0.16),
    ]:
        b.bar(x + shift, t[k], width=0.31, color=c, label=l)
    b.set(
        xticks=x,
        xticklabels=names,
        ylabel="Joint success (%)",
        ylim=(0, 68),
        title="B    Re-ranking the 31 moving candidates",
    )
    for ax in (a, b):
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=9)
    save(
        f,
        "idle",
        "Post-hoc accounting and restricted replay   /   same fitted scores and 256 starts   /   no retraining   /   mean over ten seeds",
    )
    f, (a, b) = frame("The preservation rule still trades gains for losses")
    for ax, key, title in [
        (a, "switch", "A    Switch versus native"),
        (b, "protected", "B    Calibrated rule versus native"),
    ]:
        win = table("improved", key).mean() * 100
        loss = table("lost", key).mean() * 100
        ax.bar(x, win, width=0.61, color=ink)
        ax.bar(x, -loss, width=0.61, color="#96a9b9")
        ax.axhline(0, color=ink, lw=0.8)
        for i, (w, l) in enumerate(zip(win, loss)):
            ax.text(i, w + 1, f"+{w:.1f}", ha="center", fontsize=9)
            ax.text(i, -l - 1, f"−{l:.1f}", ha="center", va="top", fontsize=9)
        ax.set(
            xticks=x,
            xticklabels=names,
            title=title,
            ylim=(-15, 44),
            ylabel="Share of all starts (%)",
        )
    save(
        f,
        "preservation",
        "Above zero, a native miss became a hit. Below zero, a native hit became a miss.   /   10 seeds × 256 starts",
    )
    f, (a, b) = frame("Larger block motions remain harder to rank")
    stats = pd.read_csv(A / "motion.csv").query('rule=="switch"')
    order = METHODS + ["actions", "rgb"]
    for ax, mobile, title in [
        (a, False, "A    Target displacement <20 px   /   101 starts"),
        (b, True, "B    Target displacement ≥20 px   /   155 starts"),
    ]:
        sub = stats[stats.mobile == mobile].set_index("method").loc[order]
        vals = 100 * sub.success
        ax.bar(np.arange(7), vals, color=[ink] * 5 + [gray] * 2, width=0.73)
        ax.axhline(100 * sub.possible.iloc[0], color=ink, ls="--", lw=1)
        for i, v in enumerate(vals):
            ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=9)
        ax.set(
            ylim=(0, 100),
            xticks=np.arange(7),
            xticklabels=names + ["Act.", "RGB"],
            title=title,
            ylabel="Joint success (%)",
        )
        ax.tick_params(axis="x", labelsize=9)
    save(
        f,
        "motion",
        "Dashed line shows the bank ceiling. Act. uses action context and candidates. RGB uses fixed color features.   /   10 seeds",
    )
    # Compare paired decisions on real held-out frames.
    scenes = np.load(D / "scenes.npz")
    df = reconstruct()
    y = np.load(A / "endpoints.npz")
    f, axes = plt.subplots(2, 4, figsize=(10.6, 6.15))
    f.subplots_adjust(
        left=0.065, right=0.99, top=0.815, bottom=0.13, wspace=0.055, hspace=0.26
    )
    f.text(
        0.015,
        0.926,
        "Matched switch choices can rescue or spoil a reachable goal",
        fontsize=15,
        weight="bold",
    )
    f.text(
        0.015,
        0.862,
        "Left: recorded stimulus. Right: simulator endpoints, with dashed goal outlines and terminal errors.",
        fontsize=10,
    )
    for j, t in enumerate(scenes["ids"]):
        for a, name, im in zip(axes[j, :2], ["Start", "Goal"], scenes["frames"][j, 2:]):
            a.imshow(im)
            a.set_title(name)
            a.axis("off")
        axes[j, 0].text(
            -0.12,
            0.5,
            f"Start {t}",
            rotation=90,
            va="center",
            transform=axes[j, 0].transAxes,
            weight="bold",
        )
        for a, key in zip(axes[j, 2:], ["H1", "CPA"]):
            r = df[
                (df.seed == 4201)
                & (df.task == t)
                & (df.rule == "switch")
                & (df.method == key)
            ].iloc[0]
            a.set(xlim=(0, 512), ylim=(512, 0), aspect="equal")
            a.axis("off")
            for state, goal in [
                (y["outcomes"][t, int(r.choice)], False),
                (y["goal"][t], True),
            ]:
                pos, theta = state[2:4], state[4]
                rot = np.array(
                    [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
                )
                pts = (
                    np.array(
                        [
                            [-60, 0],
                            [60, 0],
                            [60, 30],
                            [15, 30],
                            [15, 120],
                            [-15, 120],
                            [-15, 30],
                            [-60, 30],
                        ]
                    )
                    @ rot
                    + pos
                )
                style = dict(edgecolor=ink, ls="--" if goal else "-", lw=1.2)
                a.add_patch(
                    Polygon(pts, facecolor="none" if goal else "#b6c5d2", **style)
                )
                a.add_patch(
                    Circle(state[:2], 15, facecolor="none" if goal else ink, **style)
                )
            a.set_title(key + "   /   " + ("hit" if r.success else "miss"))
            a.text(
                0.5,
                -0.065,
                f"{r.block:.1f} px block   ·   {np.degrees(r.angle):.1f}°",
                ha="center",
                transform=a.transAxes,
                fontsize=9,
            )
    save(
        f,
        "cases",
        "Seed 4201   /   one win and one loss nearest each subgroup’s median target motion   /   green background marker is fixed by the renderer",
    )


if __name__ == "__main__":
    results()
