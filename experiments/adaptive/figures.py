"""Recreate analytical figures from archived tables only."""

from .analysis import E
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ink = "#18334a"
teal = "#007565"
red = "#ba4c32"
blue = "#5266a9"
grey = "#79909f"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#8095a5",
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)
out = E.parent / "figures"
out.mkdir(exist_ok=True)


def frame(title, tall=False):
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.25 if not tall else 4.7))
    fig.subplots_adjust(left=0.09, right=0.977, top=0.759, bottom=0.215, wspace=0.32)
    fig.text(0.016, 0.90, title, fontsize=15, weight="bold")
    for a in ax:
        a.grid(axis="y", color="#d2dfe8", alpha=0.6)
        a.set_axisbelow(True)
        a.yaxis.set_major_locator(MaxNLocator(6))
    return fig, ax


def save(fig, key, caption):
    fig.text(0.02, 0.035, caption, color="#415d73", size=9)
    for fmt in ["pdf", "png"]:
        fig.savefig(out / f"{key}.{fmt}", dpi=175, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def line(ax, g, x, y, color, name):
    a = g.groupby(x)[y].agg(["mean", "std"])
    ax.fill_between(
        a.index,
        a["mean"] - a["std"],
        a["mean"] + a["std"],
        color=color,
        alpha=0.12,
        lw=0,
    )
    ax.plot(a.index, a["mean"], lw=2, color=color, label=name)
    ax.plot(a.index[-1], a["mean"].iloc[-1], marker="s", color=color, ms=4)


def main():
    d = pd.read_csv(E / "confirm/per_seed.csv")
    z = d[d.bank == "full"]
    fig, axes = frame("The travel cap keeps part of the decision gain")
    points = [
        ("fixed", "native", "Fixed H1", ink),
        ("adaptive", "switch", "Priced switch", red),
        ("adaptive", "capped", "Capped switch", teal),
        ("adaptive", "constant", "Constant gate", blue),
    ]
    for a, panel, ti in zip(
        axes, ["balanced", "natural"], ["A    Balanced starts", "B    Natural starts"]
    ):
        for method, head, label, c in points:
            g = z[(z.panel == panel) & (z.method == method) & (z["head"] == head)]
            x, y = g.travel.mean(), g.regret.mean()
            a.errorbar(
                x,
                y,
                xerr=g.travel.std(),
                yerr=g.regret.std(),
                fmt="o",
                color=c,
                capsize=3,
                ms=6,
            )
            a.annotate(
                label,
                (x, y),
                xytext=(10 if head in ["native", "capped"] else -12, 5),
                textcoords="offset points",
                ha="left" if head in ["native", "capped"] else "right",
                color=c,
                fontsize=9.5,
                weight="bold",
            )
        a.set(
            xlim=(0.16, 0.82),
            ylim=(0, 0.35 if panel == "balanced" else 0.135),
            xlabel="Mean net arm displacement",
            ylabel="Mean regret",
            title=ti,
        )
    save(
        fig,
        "transfer",
        "64 independent seeds  /  96 starts per panel  /  32 five-command proposals  /  bars show ±1 SD across seeds  /  GPU 0",
    )
    ci = pd.read_csv(E / "intervals.csv", index_col=0)
    fig, axes = frame("The same controller helps the baseline", True)
    fig.subplots_adjust(left=0.145, wspace=0.58)
    for a, panel, title in zip(
        axes, ["balanced", "natural"], ["A    Balanced regret", "B    Natural regret"]
    ):
        for i, (c, name) in enumerate(
            [
                ("fixed.native", "H1 native"),
                ("fixed.capped", "H1 capped"),
                ("pooled.capped", "Pooled capped"),
                ("direct.capped", "Direct capped"),
            ]
        ):
            r = ci.loc[panel + " capped " + c + " regret"]
            a.errorbar(
                r["mean"],
                3 - i,
                xerr=r.hi - r["mean"],
                fmt="o",
                color=teal if i == 0 else blue,
                capsize=3,
            )
        a.axvline(0, color=ink, lw=1, ls=":")
        a.set(
            yticks=range(4),
            yticklabels=["Direct capped", "Pooled capped", "H1 capped", "H1 native"],
            title=title,
            ylim=(-0.6, 3.6),
            xlabel="Adaptive capped minus control",
        )
        a.xaxis.set_major_locator(MaxNLocator(5))
    save(
        fig,
        "credit",
        "Paired 95% simultaneous intervals  /  30,000 seed resamples  /  negative favors adaptive capped  /  64 seeds  /  GPU 0",
    )
    fig, (a, b) = frame("Positive descent on both axes requires asymmetric allocation")
    t = pd.read_csv(E / "transverse.csv")
    for name, c in [("H1", red), ("CPA", teal)]:
        g = t[t.method == name].drop_duplicates("angle")
        a.plot(g.angle, 1000 * g.margin, label=name, color=c, lw=2)
    a.axhline(0, color=ink, ls=":", lw=1)
    a.axvspan(-0.78058689, 0.50432758, color=teal, alpha=0.08)
    a.set(
        title="A    Sensitivity to the arm estimate",
        ylabel="Slope above lower fold × 1,000",
        xlabel="Signed tilt toward competitor (degrees)",
    )
    a.legend(loc="upper right")
    r = pd.read_csv(E / "certificate.csv")
    for i, (key, c) in enumerate([("H1", grey), ("spectral", blue), ("CPA", teal)]):
        b.bar(
            np.array([0, 1]) + (i - 1) * 0.235,
            1000 * r[r.method == key].rate,
            width=0.22,
            color=c,
            label=key,
        )
    b.set(
        xticks=[0, 1],
        xticklabels=["Direction 1", "Direction 2"],
        ylabel="Minimum descent × 1,000",
        title="B    Exact asymmetric model",
        ylim=(-1.4, 1.28),
    )
    b.axhline(0, color=ink, lw=1)
    b.legend(ncol=3, loc="upper center", fontsize=9)
    save(
        fig,
        "proof",
        "Analytical population model  /  A: 81 tilts, b = .402  /  B: two history coordinates, 10% leakage limit  /  positive rates permit descent",
    )
    fig, (a, b) = frame("Direction recovery depends on the calibration design")
    t = pd.read_csv(E / "identification.csv")
    names = ["factorial", "near", "shifted", "swapped", "absent"]
    for i, name in enumerate(names):
        v = t[t["case"] == name]["first"]
        a.scatter(
            i + np.linspace(-0.12, 0.12, len(v)),
            np.sort(v),
            s=7,
            alpha=0.35,
            color=teal if i == 0 else grey,
        )
        a.plot([i - 0.19, i + 0.19], [v.mean()] * 2, c=ink, lw=2)
    a.set(
        xticks=range(5),
        xticklabels=["Valid", "Near rank\nloss", "Shift", "Swapped", "Absent"],
        ylabel="Target overlap",
        title="A    First-moment estimator",
        ylim=(-0.04, 1.06),
    )
    c = pd.read_csv(E / "controlled.csv.gz")
    c = c[(c["case"] == "sym") & (c.fit == "joint")]
    for method, color, label in [
        ("fixed_previous", grey, "Previous"),
        ("adaptive_H1", red, "H1"),
        ("adaptive_CPA", teal, "CPA = spectral"),
    ]:
        line(b, c[c.method == method], "step", "low", color, label)
    b.axhline(0.643403, color=ink, ls=":", lw=1)
    b.set(
        xticks=[0, 400, 800, 1200, 1600],
        title="B    Symmetric training",
        xlabel="Joint gradient updates",
        ylabel="Weaker object fraction",
    )
    b.legend(fontsize=8.5, loc="upper left", ncol=2)
    save(
        fig,
        "calibration",
        "64 controlled seeds  /  dots and mean in A  /  mean ±1 SD in B  /  dotted reference .6434 applies to aligned axes  /  GPU 0",
    )
    fig, (a, b) = frame("The controlled advantage weakens under asymmetric competition")
    t = pd.read_csv(E / "prices.csv.gz")
    for ax, key, name in [(a, "sym", "A    Symmetric"), (b, "asym", "B    Asymmetric")]:
        for method, color, label in [
            ("adaptive_H1", red, "H1"),
            ("adaptive_spectral", blue, "Spectral"),
            ("adaptive_CPA", teal, "CPA"),
            ("direct_gain", ink, "Direct gain"),
        ]:
            g = t[(t["case"] == key) & (t.fit == "joint") & (t.method == method)]
            line(ax, g, "price", "gap", color, label)
        ax.axvline(0.25, ls=":", color=grey)
        ax.set(
            xlabel="Intervention cost",
            ylabel="Excess decision cost",
            title=name,
            ylim=(-0.003, 0.056),
        )
        ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    save(
        fig,
        "decisions",
        "64 seeds  /  joint fits  /  16,384 conditional draws per seed  /  mean ±1 SD  /  dotted line marks the primary cost of .25  /  GPU 0",
    )


if __name__ == "__main__":
    main()
