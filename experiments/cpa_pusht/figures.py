"""All charts use saved tables. The two scene illustrations plot simulator geometry."""

from .analysis import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

ink = "#16344c"
blue = "#5266ae"
green = "#007468"
red = "#b34228"
grey = "#7994a6"
light = "#e4ebee"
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
        "axes.edgecolor": grey,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)
O = D.parent / "figures"
O.mkdir(exist_ok=True)


def frame(title):
    f, ax = plt.subplots(1, 2, figsize=(10.4, 4.55))
    f.subplots_adjust(left=0.09, right=0.975, top=0.745, bottom=0.215, wspace=0.35)
    f.text(0.016, 0.90, title, fontsize=15, weight="bold")
    for a in ax:
        a.set_axisbelow(True)
        a.grid(axis="y", color=light, lw=0.7)
        a.yaxis.set_major_locator(MaxNLocator(6))
    return f, ax


def save(f, name, caption):
    f.text(0.018, 0.033, caption, color="#456379", size=9)
    for fmt in ("pdf", "png"):
        f.savefig(O / (name + "." + fmt), dpi=175, bbox_inches="tight", pad_inches=0.12)
    plt.close(f)


def cases():
    f, axes = plt.subplots(2, 3, figsize=(9.3, 6.25))
    f.subplots_adjust(
        top=0.84, bottom=0.097, left=0.09, right=0.985, hspace=0.23, wspace=0.02
    )
    f.text(
        0.03,
        0.94,
        "A closer block can still miss the joint goal",
        weight="bold",
        size=16,
    )
    f.text(
        0.03,
        0.885,
        "Orange shows the pusher. Blue shows the block. Dashed green outlines mark both targets.",
        size=10,
    )
    for i, case in enumerate(read(D / "examples.json")):
        for k, (a, trajectory) in enumerate(zip(axes[i], case["states"])):
            path = np.array(trajectory)
            goal = np.array(case["goal"])
            a.set(xlim=(-16, 528), ylim=(512, -40), xticks=[], yticks=[], aspect="equal")
            a.set_facecolor("#f4f7f9")
            for sp in a.spines.values():
                sp.set_visible(False)

            def draw(x, c, e, opacity, ls):
                t = x[4]
                r = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
                v = np.array(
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
                a.add_patch(
                    Polygon(
                        v @ r + x[2:4],
                        facecolor=c,
                        edgecolor=e,
                        alpha=opacity,
                        linestyle=ls,
                        lw=1.4,
                    )
                )

            draw(path[0], "#ccd6df", grey, 0.7, "-")
            draw(path[-1], blue, ink, 0.85, "-")
            draw(goal, "none", green, 1, "--")
            a.add_patch(
                Circle(goal[:2], 15, edgecolor=green, facecolor="none", ls="--", lw=1.5)
            )
            a.plot(*path[:, :2].T, c=red, lw=1.35)
            a.scatter(*path[0, :2], s=16, facecolor="white", edgecolors=red, zorder=4)
            a.add_patch(
                Circle(
                    path[-1, :2], 15, facecolor=red, edgecolor="white", lw=0.8, zorder=5
                )
            )
            err = np.linalg.norm(path[-1, 2:4] - goal[2:4])
            a.set_title(
                ["Native", "Capped switch", "Expert reference"][k] + f"   {err:.1f} px",
                fontsize=10,
            )
            if k == 0:
                a.set_ylabel(
                    ("Largest gain" if i == 0 else "Largest harm")
                    + f"  /  {case['task']}",
                    weight="bold",
                )
    save(
        f,
        "examples",
        "Seed 4200, frozen A  /  extremes selected by change in block XY error  /  25 commands  /  grey shows the starting block",
    )


def main():
    cases()
    z = pd.read_csv(D / "per_seed.csv")
    f, (a, b) = frame("Block regret and joint success tell different stories")
    heads = ["native", "cap_constant", "cap_switch"]
    for ax, k, title, ylabel in [
        (a, "regret", "A    Block regret   ↓", "Pixels above bank minimum"),
        (b, "success", "B    Joint success   ↑", "Terminal hit rate (%)"),
    ]:
        for i, (h, label, c) in enumerate(
            zip(
                heads,
                ["Native", "Capped constant", "Capped switch"],
                [ink, blue, green],
            )
        ):
            v = z[z["head"] == h].pivot(index="seed", columns="method", values=k)[
                METHODS
            ] * (100 if k == "success" else 1)
            ax.errorbar(
                np.arange(5) + (i - 1) * 0.21,
                v.mean(),
                yerr=v.std(),
                fmt="o",
                color=c,
                capsize=3,
                label=label,
                ms=5,
            )
        ax.set(
            xticks=np.arange(5),
            xticklabels=["A", "E", "H1", "Spectral", "CPA"],
            title=title,
            ylabel=ylabel,
        )
    f.legend(
        *a.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.53, 0.892),
        ncol=3,
    )
    save(
        f,
        "performance",
        "10 matched seeds  /  mean ±1 SD  /  256 starts × 32 candidates  /  A and E frozen, other encoders fine-tuned from A  /  GPU 0",
    )
    v = pd.read_csv(D / "representations.csv")
    f, (a, b) = frame("Readout and isolated motion probe different properties")
    for ax, fields, title, ylabel in [
        (
            a,
            ["pusher", "block", "rotation"],
            "A    Held-out linear readout   ↑",
            "Median test R²",
        ),
        (
            b,
            ["agent_error", "block_error"],
            "B    Independent translations   ↓",
            "Median relative error",
        ),
    ]:
        for i, (k, c) in enumerate(zip(fields, [blue, green, grey])):
            x = v.pivot(index="seed", columns="method", values=k)[METHODS]
            ax.errorbar(
                np.arange(5) + (i - (len(fields) - 1) / 2) * 0.21,
                x.median(),
                yerr=np.vstack([x.median()-x.quantile(.25), x.quantile(.75)-x.median()]),
                fmt="o",
                color=c,
                capsize=3,
                ms=5,
                label=["Pusher", "Block", "Orientation"][i],
            )
        ax.set(
            xticks=np.arange(5),
            xticklabels=["A", "E", "H1", "Spectral", "CPA"],
            title=title,
            ylabel=ylabel,
        )
    b.axhline(1, c=ink, ls=":", lw=1)
    f.legend(
        *a.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.53, 0.892),
        ncol=3,
    )
    save(
        f,
        "content",
        "10 seeds, median and IQR  /  256 readout test clips  /  24 paths per body  /  dotted line gives zero-motion error  /  GPU 0",
    )
    f, (a, b) = frame("Can CPA improve on matched visual baselines?")
    f.subplots_adjust(left=0.18, wspace=0.24)
    ci = pd.read_csv(D / "intervals.csv")
    ix = [
        "CPA.native - H1.native",
        "CPA.native - spectral.native",
        "CPA.cap_switch - H1.cap_switch",
        "CPA.cap_switch - spectral.cap_switch",
        "A.cap_switch - A.native",
        "E.cap_switch - E.native",
    ]
    for ax, k, t in [
        (a, "regret", "A    Regret difference (px)   ↓"),
        (b, "success", "B    Hit rate difference (pp)   ↑"),
    ]:
        for i, g in enumerate(ix):
            r = ci[(ci.metric == k) & (ci.contrast == g)].iloc[0]
            scale = 100 if k == "success" else 1
            ax.errorbar(
                r["mean"] * scale,
                5 - i,
                xerr=(r.hi - r["mean"]) * scale,
                fmt="o",
                color=green if i < 4 else blue,
                capsize=3,
            )
        ax.set(
            yticks=range(6),
            yticklabels=(
                [
                    "E switch − native",
                    "A switch − native",
                    "CPA − spectral  /  cap",
                    "CPA − H1  /  cap",
                    "CPA − spectral",
                    "CPA − H1",
                ]
                if ax == a
                else []
            ),
            title=t,
            ylim=(-0.6, 5.6),
        )
        ax.axvline(0, lw=1, ls=":", c=ink)
        ax.xaxis.set_major_locator(MaxNLocator(6))
    save(
        f,
        "effects",
        "95% simultaneous intervals  /  crossed resampling of 10 seeds and 256 starts  /  10,000 draws  /  switch uses the common cap",
    )
    m = pd.read_csv(D / "masks.csv")
    f, (a, b) = frame("What the conditioning rule actually optimized")
    for i, key in enumerate(["spectral", "CPA"]):
        q = m[m.method == key].sort_values("seed")
        for ax, k in [(a, "mean"), (b, "weak")]:
            ax.scatter(
                np.arange(10) + (i - 0.5) * 0.19,
                q[k],
                c=[blue, green][i],
                s=31,
                label=key,
            )
    for ax, t in [
        (a, "A    Average alignment contrast"),
        (b, "B    Smaller alignment contrast"),
    ]:
        ax.set(
            xticks=range(10),
            xticklabels=[str(i) for i in range(10)],
            title=t,
            xlabel="Training seed minus 4200",
            ylabel="Normalized score",
        )
        ax.axhline(0, lw=1, ls=":", c=ink)
    f.legend(
        *a.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.53, 0.892),
        ncol=2,
    )
    save(
        f,
        "mask",
        "Individual seeds  /  training clips only  /  10% leakage limit  /  H1 has zero correction  /  these scores are calibration proxies",
    )


if __name__ == "__main__":
    main()
