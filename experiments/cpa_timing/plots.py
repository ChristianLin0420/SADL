"""Figures generated from portable replay tables. No GPU access."""

from .analysis import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import matplotlib.lines as lines

C = {
    "CE": "#007969",
    "CL": "#b94916",
    "HC": "#374c6a",
    "SE": "#9168ae",
    "SL": "#ca92cf",
    "A": "#777777",
    "CS": "#b2a160",
    "HE": "#476eae",
    "HL": "#a5b7cf",
    "actions": "#595650",
    "rgb": "#746b51",
}
LABEL = dict(
    CE="Early CPA",
    CL="Late CPA",
    HC="Common H1",
    SE="Early spectral",
    SL="Late spectral",
    CS="Shifted history",
    HE="Early H1",
    HL="Late H1",
    A="Base",
    actions="Commands",
    rgb="RGB proxy",
)
focus = ["CE", "CL", "HC", "SE"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bdcbd1",
        "axes.labelcolor": "#27384d",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "figure.dpi": 120,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
    }
)


def title(fig, name, sub):
    fig.text(0.04, 0.957, name, fontsize=16, weight="bold", color="#16324a")
    fig.text(0.04, 0.911, sub, fontsize=10, color="#3b535e")


def save(fig, k):
    for ext in ["pdf", "png"]:
        fig.savefig(D / (k + "." + ext), dpi=165, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def legend(fig, arms):
    fig.legend(
        [lines.Line2D([], [], color=C[a], lw=2.5) for a in arms],
        [LABEL[a] for a in arms],
        loc="lower center",
        ncol=len(arms),
        frameon=False,
    )


def timeline(ax):
    ax.axvspan(4352, 5017, color="#ebeff2", zorder=-2)
    ax.axvline(2304, color="#becad1", ls="--", zorder=-1)
    ax.set_xticks(
        [256, 2304, 4352, 5017],
        ["256", "2,304", "4,352", "5,017"],
        rotation=40,
        fontsize=8,
    )
    ax.grid(axis="y", color="#ddd", alpha=0.4)
    ax.set_xlim(0, 5100)


def trace(ax, df, k, arms=focus):
    for arm in arms:
        d = df[df.arm == arm].groupby("step")[k].agg(["mean", "sem"]).dropna()
        ax.plot(
            d.index,
            d["mean"],
            color=C[arm],
            marker="." if len(d) < 20 else None,
            label=LABEL[arm],
        )
        ax.fill_between(
            d.index,
            (d["mean"] - d["sem"]).to_numpy(),
            (d["mean"] + d["sem"]).to_numpy(),
            color=C[arm],
            alpha=0.11,
        )
    timeline(ax)


def recovery():
    df = pd.read_csv(D / "curves.csv")
    for name, key in (
        ("displacement", "error"),
        ("sensitivity", "raw"),
        ("readout", "r2"),
    ):
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
        title(
            fig,
            {
                "error": "Can the representation track each isolated movement?",
                "raw": "How far does the representation move?",
                "r2": "What can a linear readout recover on validation?",
            }[key],
            {
                "error": "Relative displacement error. Lower is better. A stationary readout scores 1.",
                "raw": "RMS feature displacement in latent units. Scale can change independently of content.",
                "r2": "Mean coordinate R². Higher is better.",
            }[key]
            + " Bands show ±1 seed SE. Gray marks the common tail.",
        )
        for i, v in enumerate(["H", "Z"]):
            for j, (k, l) in enumerate(
                zip(
                    ["rotation", "block", "agent"],
                    ["Block rotation", "Block translation", "Pusher translation"],
                )
            ):
                ax = axes[i, j]
                trace(ax, df[(df.view == v) & (df.factor == k)], key)
                ax.set_title(
                    ("Encoder" if i == 0 else "Projection") + "  /  " + l, fontsize=11
                )
        fig.subplots_adjust(top=0.815, bottom=0.14, wspace=0.33, hspace=0.58)
        legend(fig, focus)
        save(fig, name)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    title(
        fig,
        "Exposure, predictive loss and geometry",
        "Train curves average 64 updates. Leakage and contrast use refitted diagnostic directions. Shading shows ±1 seed SE.",
    )
    dose = pd.read_csv(D / "dose.csv")
    z = df[(df.view == "Z") & (df.factor == "rotation")]
    for ax, (frame, k, label) in zip(
        axes.ravel(),
        [
            (dose, "pred", "Prediction MSE"),
            (z, "rank", "Projected effective rank"),
            (z, "motion", "Validation motion AUC"),
            (dose, "clip_delta", "Clipped gradient distance"),
            (z, "weak", "Minimum proxy contrast"),
            (z, "leak", "Protected leakage"),
        ],
    ):
        trace(
            ax,
            frame,
            k,
            focus if k in ["rank", "pred", "motion"] else ["CE", "CL", "SE"],
        )
        if k == "leak":
            ax.axhline(0.1, color="#999", ls=":")
        if k == "weak":
            ax.axhline(0, color="#999", ls=":")
        ax.set_title(label, fontsize=11)
    fig.subplots_adjust(top=0.815, bottom=0.14, wspace=0.35, hspace=0.6)
    legend(fig, focus)
    save(fig, "exposure")


def decision():
    df = pd.read_csv(D / "summary.csv")
    a = df[(df.split == "fresh") & (df.rule == "switch")].set_index("arm")
    names = ["CE", "CL", "HC", "SE", "SL", "CS", "HE", "HL", "A", "actions", "rgb"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 6), sharey=True)
    title(
        fig,
        "Joint success on the same action bank",
        "The switched scorer uses all 32 candidates. Hollow points omit idle. Coverage is the fraction with any successful action.",
    )
    for ax, k in zip(axes, ["fresh", "large", "small"]):
        sl = df[df.split == k]
        x = sl[sl.rule == "switch"].set_index("arm").loc[names]
        y = sl[sl.rule == "moving"].set_index("arm").loc[names]
        ax.set_title(
            dict(fresh="All", large="Block goal ≥20 px", small="Block goal <20 px")[k]
            + f"  ·  {int(x.starts.iloc[0])}\n{100*x.coverage.iloc[0]:.1f}% coverage",
            fontsize=11,
        )
        ax.set_xlim(0.49, 0.75)
        for i, n in enumerate(names):
            u, v = x.success.iloc[i], y.success.iloc[i]
            ax.plot([u, v], [i - 0.10, i + 0.10], color=C[n])
            ax.scatter(v, i + 0.10, s=24, facecolor="white", edgecolor=C[n], zorder=3)
            ax.scatter(u, i - 0.10, color=C[n], s=23, zorder=4)
            ax.text(max(u, v) + 0.009, i, f"{u*100:.1f}", va="center", fontsize=8)
        ax.set_yticks(range(len(names)), [LABEL[n] for n in names])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y", alpha=0.2)
    axes[0].invert_yaxis()
    fig.subplots_adjust(top=0.76, left=0.16, wspace=0.10)
    save(fig, "decisions")
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    title(
        fig,
        "Paired effects after the common tail",
        "Positive values favor early CPA. Horizontal lines are simultaneous 95% intervals across all 15 contrasts.",
    )
    c = pd.read_csv(D / "contrasts.csv")
    for i, ax in enumerate(axes):
        sub = c[c.contrast.str.startswith(("rotation", "agent")) == bool(i)]
        labels = []
        for j, (_, row) in enumerate(sub.iterrows()):
            k = row.contrast.split("_")
            n = k[-1]
            labels.append(
                (
                    dict(
                        agent="Pusher vs ",
                        rotation="Rotation vs ",
                        interaction="Timing vs ",
                        large="Large vs ",
                        small="Small vs ",
                    ).get(k[0], "vs ")
                )
                + LABEL[n]
            )
            mult = 1 if i else 100
            color = C["CE"] if row.low > 0 else C["CL"] if row.high < 0 else C["HC"]
            ax.hlines(j, row.low * mult, row.high * mult, color=color, lw=1.7)
            ax.scatter(row["mean"] * mult, j, s=25, color=color)
        ax.set_yticks(range(len(sub)), labels, fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color="#879ba6", ls="--")
        ax.grid(axis="x", alpha=0.18)
        ax.set_title(
            ["Joint success  /  percentage points", "Displacement error reduction"][i],
            fontsize=11,
        )
    fig.subplots_adjust(top=0.79, bottom=0.10, left=0.23, wspace=0.75)
    save(fig, "intervals")


def pulse():
    d = pd.read_csv(D / "pulses.csv")
    d = (
        d[d.view == "Z"]
        .drop(columns="view")
        .set_index(["arm", "launch", "seed", "offset"])
    )
    delta = (d.loc["C"] - d.loc["H"]).reset_index()
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
    title(
        fig,
        "Does a short CPA pulse persist under H1?",
        "Validation R² difference from the matched H1 fork. Thin lines show seeds. Gray marks the common continuation.",
    )
    for i, l in enumerate([256, 2304]):
        for j, k in enumerate(["rotation", "block", "pusher"]):
            ax = axs[i, j]
            t = delta[delta.launch == l].pivot(index="offset", columns="seed", values=k)
            ax.axhline(0, ls="--", color="#9cabb2")
            ax.axvspan(16, 80, color="#ebeff2")
            col = C[["CE", "CL"][i]]
            ax.plot(t.index, t.values, color=col, alpha=0.23, lw=0.9)
            ax.plot(t.index, t.mean(axis=1), color=col, lw=2, marker=".")
            ax.set_title(["Early", "Late"][i] + "  /  " + k.title(), fontsize=11)
            ax.set_xticks(t.index)
            ax.set_xlabel("Updates since fork")
    fig.subplots_adjust(top=0.815, bottom=0.10, wspace=0.35, hspace=0.6)
    save(fig, "pulses")


if __name__ == "__main__":
    recovery()
    decision()
    pulse()
