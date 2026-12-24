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


from .analysis import E
from .math_checks import points
from .plan import cut, beta, risk
from scipy.optimize import brentq


def run():
    (D / "figures").mkdir(exist_ok=True)
    z = read("controlled_means")
    fig, a, b = panels("The shared command shifts the incumbent away from zero")
    for r, col, name, key in [
        (0, red, "H1", "H1"),
        (0.2, teal, "Selective", "empirical"),
    ]:

        def fold(b):
            c = 0.05 * np.sqrt(b)
            x = (1 - np.sqrt(1 - 4 * (c / 0.36) ** (2 / 3))) / 2
            return (
                b
                - 0.0025
                - 0.3
                - beta * (0.3 + r)
                - 0.18 * x
                - c * (1 - 2 * x) / np.sqrt(x * (1 - x))
            )

        critical = brentq(fold, 0.35, 0.43)
        a.axvline(critical, color=col, ls=":", lw=1)
        for bi in np.linspace(0.388, 0.429, 220):
            roots = points(bi, r, 1)
            a.scatter(
                [bi] * len(roots),
                roots,
                c=[col, ink, col] if len(roots) == 3 else [col],
                s=3,
                alpha=0.85,
            )
        g = z.query("fit=='joint' and step==1600 and method==@key and b>.35")
        a.scatter(
            g.b,
            g.obj,
            facecolors="white",
            edgecolors=col,
            label=name,
            s=42,
            zorder=5,
            lw=1.75,
        )
        g = z.query("fit=='stochastic' and step==1600 and method==@key")
        b.plot(np.arange(7), 100 * g.both, lw=2.4, color=col, marker="o", label=name)
    a.set(
        title="Analytic branches and joint fits",
        xlabel="Competing action strength b",
        ylabel="Object fraction",
        ylim=(0, 1),
    )
    a.legend(loc="center left")
    b.set_xticks(range(7), [f"{q:.3f}"[1:] for q in g.b])
    b.set(
        title="Noisy training across 16 seeds",
        xlabel="Competing action strength b",
        ylabel="Both axes above boundary (%)",
        ylim=(-5, 105),
    )
    b.legend(loc="center right")
    save(fig, "phase")
    fig, a, b = panels("A selective update removes the inferior well")
    x = np.linspace(0.04, 0.99, 220)
    X, Y = np.meshgrid(x, x)
    for ax, r, title in [(a, 0, "H1 or uniform"), (b, 0.2, "Selective oracle")]:
        ax.grid(False)
        cost = lambda t: 1000 * (
            (0.402 - 0.0025 - 0.3 - beta * (0.3 + r)) * t
            - 0.09 * t * t
            - 0.1 * np.sqrt(0.402 * t * (1 - t))
        )
        img = cost(X) + cost(Y)
        ax.contourf(X, Y, img, levels=32, cmap="viridis")
        ax.contour(X, Y, img, levels=24, colors="white", linewidths=0.38, alpha=0.65)
        roots = points(0.402, r, 1)
        for u in roots:
            for v in roots:
                center = abs(u - 0.405957) < 0.001 or abs(v - 0.405957) < 0.001
                ax.scatter(
                    u,
                    v,
                    s=47,
                    color="white" if center else "#ff9555",
                    edgecolors=ink,
                    marker="X" if center else "o",
                )
        ax.set(
            xlabel="First object fraction", ylabel="Second object fraction", title=title
        )
    save(fig, "landscape")
    fig, a, b = panels("The barrier is a saddle in the full free-plane chart")
    h = read("hessian").query("b==.402 and common==1 and history in ['H1','nuisance']")
    for i, (row, label, col) in enumerate(
        zip(
            h.itertuples(),
            ["Low", "Barrier", "High", "Selective"],
            [red, gold, ink, teal],
        )
    ):
        a.scatter(
            np.arange(4) + 0.08 * i,
            [row.e1, row.e2, row.e3, row.e4],
            color=col,
            label=label,
            s=34,
        )
    a.axhline(0, color=ink, lw=1)
    a.legend(ncol=2, loc="upper left")
    a.set_xticks(np.arange(4) + 0.12, ["1", "2", "3", "4"])
    a.set(
        title="All four tangent eigenvalues",
        xlabel="Sorted eigenvalue",
        ylabel="Profile curvature",
        ylim=(-0.068, 0.25),
    )
    for key, col, name in [
        ("H1", red, "H1"),
        ("budget", blue, "Budget"),
        ("empirical", teal, "Selective"),
    ]:
        q = z.query("b==.402 and method==@key and fit=='stochastic'")
        b.plot(q.step, q.obj, lw=2, color=col, marker="o", label=name)
    b.axhline(cut, ls=":", color=ink)
    b.set(
        title="Joint stochastic fitting",
        xlabel="Update",
        ylabel="Mean free object fraction",
        ylim=(0, 1),
    )
    b.legend(loc="center right")
    save(fig, "curvature")
    fig, a, b = panels("Detecting a switch does not establish its identity")
    levels = ["main", "sensor", "rare", "absent", "constant", "gain", "swap"]
    q = (
        read("identification_means")
        .query("n==32768 and anchor=='pilot'")
        .set_index("case")
        .loc[levels]
    )
    for ax, v, headline in [
        (a, q.overlap, "Object-plane overlap"),
        (b, q.active, "Empirical intervention frequency"),
    ]:
        ax.barh(
            range(7), v, color=[teal, teal, gold, blue, blue, blue, red], height=0.55
        )
        ax.set_yticks(
            range(7),
            ["Main", "Noisy", "Rare", "Absent", "Always", "Two gains", "Swapped"],
        )
        ax.invert_yaxis()
        ax.set(title=headline, xlim=(0, 1.08), xlabel="Mean across 16 seeds")
    save(fig, "identity")
    fig, a, b = panels("Decision gains shrink with an estimated arm anchor")
    x = np.linspace(0, 1, 180)
    a.plot(x, [risk(t) for t in x], lw=2, color=ink)
    a.axvline(cut, ls="--", color=blue)
    a.text(0.60, 0.009, "Threshold\n0.6434", ha="right", color=blue)
    a.set(
        title="Optimal rule with equal fractions",
        xlabel="Object fraction",
        ylabel="Excess cost",
    )
    q = read("qda").groupby(["method", "fit"]).excess.mean().unstack()
    keys = ["H1", "uniform", "budget", "spectral", "empirical"]
    for i, (key, col, name) in enumerate(
        [("stochastic", teal, "Exact"), ("pilot_stochastic", gold, "Pilot")]
    ):
        b.barh(
            np.arange(5) + 0.35 * i,
            q.loc[keys, key],
            height=0.32,
            color=col,
            label=name,
        )
    b.set_yticks(
        np.arange(5) + 0.175, ["H1", "Uniform", "Budget", "Spectral", "Selective"]
    )
    b.set(title="Fitted decision readout", xlabel="Excess cost", xlim=(0, 0.052))
    b.legend(loc="upper right")
    save(fig, "decision")
    fig, a, b = panels("Protection stabilizes the code but leaves decision error")
    q = read("learning").query("step==800 and k==4")
    for key, col, name in [
        ("free_additive", red, "Free + penalty"),
        ("fixed_additive", gold, "Protected + penalty"),
        ("fixed_empirical", teal, "Protected selective"),
    ]:
        g = q[q.method == key]
        a.scatter(g.cond, g.arm, color=col, label=name, alpha=0.75, s=28)
    a.set(
        xscale="log",
        title="One point per seed",
        xlabel="Encoder condition number",
        ylabel="Held-out arm R²",
    )
    a.legend(loc="lower left")
    sub = read("probe_means").query("panel=='balanced'")
    base = (
        read("summary")
        .query("panel=='balanced' and method=='fixed_H1'")
        .set_index("bank")
    )
    for i, (bank, col) in enumerate([("pair", blue), ("full", teal)]):
        q = sub.query("bank==@bank").set_index("method")
        b.bar(
            np.arange(3) + 0.34 * i,
            [
                base.loc[bank, "regret"],
                q.loc["fixed_H1", "regret"],
                q.loc["simulation", "regret"],
            ],
            width=0.32,
            color=col,
            label=["Two choices", "All 32"][i],
        )
    b.set_xticks(np.arange(3) + 0.17, ["Native", "Probe", "Simulator"])
    b.legend(loc="upper right")
    b.set(title="Balanced decisions", ylabel="Realized regret", ylim=(0, 0.365))
    save(fig, "archive")


if __name__ == "__main__":
    run()
