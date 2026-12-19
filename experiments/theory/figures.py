import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .analysis import D, read
import numpy as np

ink, teal, red, gold, blue = "#16324A", "#008074", "#B44231", "#B67909", "#5066B3"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.edgecolor": "#9BAFBB",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
    }
)


def panels(title):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.95))
    fig.subplots_adjust(left=0.085, right=0.976, bottom=0.17, top=0.76, wspace=0.32)
    fig.text(0.02, 0.9, title, fontsize=15, weight="bold")
    for a in axs:
        a.grid(axis="y", alpha=0.25)
        a.set_axisbelow(True)
    return fig, *axs


def save(fig, name):
    for fmt in ("pdf", "png"):
        fig.savefig(
            D / "figures" / (name + "." + fmt),
            dpi=165,
            bbox_inches="tight",
            pad_inches=0.14,
        )
    plt.close(fig)


def run():
    (D / "figures").mkdir(exist_ok=True)
    fig, a, b = panels("Joint fitting delays escape above the critical weight")
    z = read("angles").query("init>0 and step<=800")
    for r, col in [(1, gold), (1.5, teal), (2, blue)]:
        for fit, ls in [("joint", "-"), ("profile", "--")]:
            g = z[(z.ratio == r) & (z.fit == fit)]
            a.plot(
                g.step,
                g.object,
                ls,
                lw=2,
                color=col,
                label=f"{r:g} × critical" if ls == "-" else None,
            )
    a.set(
        title="Object fraction by update",
        xlabel="Solid joint    /    Dashed profiled",
        ylabel="Squared sine of angle",
    )
    a.legend(loc="upper left")
    z = read("bridge").query("step==2200")
    for n, col in [(4096, gold), (32768, blue), (131072, teal)]:
        g = z[z.n == n].groupby("ratio")["obj"]
        b.errorbar(
            g.mean().index,
            g.mean(),
            yerr=g.sem(),
            color=col,
            lw=2,
            marker="o",
            label=f"{n:,}",
        )
    b.legend(title="Pairs / fold", loc="lower right")
    b.set(
        title="Estimated operator at update 2,200",
        xlabel="Weight / population threshold",
        ylabel="Mean object fraction",
    )
    save(fig, "escape")
    fig, a, b = panels("Rare contact requires more data for reliable intervention")
    z = read("finite").query("method=='cross'")
    for p, col in [(0.01, red), (0.05, teal), (0.2, blue)]:
        for sigma, ls in [(0, "-"), (0.3, "--")]:
            g = z[(z.p == p) & (z.sigma == sigma)].groupby("n").mean(numeric_only=True)
            for ax, y in [(a, g.overlap), (b, g.risk / g.bayes)]:
                ax.plot(
                    g.index,
                    y,
                    ls,
                    lw=2,
                    marker="o",
                    color=col,
                    label=f"{p:.0%}" if not sigma else None,
                )
                ax.set_xscale("log")
                ax.set_xticks(g.index, ["512", "4k", "33k", "131k"])
                ax.set_xlabel("Independent pairs per fold")
    b.axhline(1, color=ink, ls=":", lw=1.3)
    b.text(1700, 0.9, "Arm-only Bayes risk", fontsize=9)
    a.set(title="Contact-plane overlap", ylabel="Mean squared cosine", ylim=(0, 1.05))
    a.legend(ncol=3, loc="lower right")
    b.set(title="Excess cost relative to arm only", ylabel="Risk ratio", ylim=(0, 1.48))
    save(fig, "finite")
    fig, a, b = panels("The arm is vulnerable when the estimated signal is weak")
    z = read("learning")
    for key, col, ls in [
        ("CPA", ink, "-"),
        ("CPA+H", teal, "-"),
        ("CPA+oracle", blue, "--"),
        ("SV", gold, "--"),
    ]:
        g = z[z.method == key].groupby("step").mean(numeric_only=True)
        a.plot(g.index, g.obj, ls, marker="o", lw=2, color=col, label=key)
    a.set(title="Object acquisition", xlabel="Adam update", ylabel="Held-out object R²")
    a.legend(loc="lower right")
    for key, col in [("CPA", ink), ("CPA+H", teal)]:
        g = z[(z.method == key) & (z.step == 800)]
        b.scatter(g.condition, g.arm, c=col, label=key, s=34)
        for row in g[g.arm < 0.8].itertuples():
            b.annotate(
                str(row.seed),
                (row.condition, row.arm),
                xytext=(-36, -3),
                textcoords="offset points",
                fontsize=8,
            )
    b.set(
        title="Final encoder by seed",
        xlabel="Encoder condition number",
        ylabel="Held-out arm R²",
        ylim=(0.4, 1.05),
        xlim=(0, 34),
    )
    b.legend(loc="lower left")
    save(fig, "transfer")
    fig, a, b = panels("Paired choices give no clear CPA-specific gain")
    z = read("intervals")
    keys = [
        "H1",
        "scalar",
        "CPA",
        "H1+H",
        "scalar+H",
        "quadratic",
        "inverse",
        "bilinear",
    ]
    for ax, k, label in [
        (a, "regret", "Balanced regret change"),
        (b, "travel", "Balanced arm travel change"),
    ]:
        g = z[z.metric == k].set_index("control").loc[keys]
        ax.axvline(0, color=ink, lw=1)
        if k == "travel":
            ax.axvline(0.02, color=red, ls="--")
        ix = np.arange(len(keys))
        ax.errorbar(
            g.estimate, ix, xerr=g.upper - g.estimate, fmt="o", color=teal, capsize=3
        )
        ax.set_yticks(ix, keys)
        ax.invert_yaxis()
        ax.set(title=label, xlabel="CPA+H minus listed control")
    save(fig, "decision")


if __name__ == "__main__":
    run()
