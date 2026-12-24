"""Archive and current diagnostics kept distinct. All intervals resample seeds."""

from .report import E, read, pd, np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

F = E.parent / "figures"
F.mkdir(exist_ok=True)
ink, blue, teal, red, gray = "#16324A", "#3967A9", "#007B70", "#BD4C28", "#647A8B"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b5c6ce",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "xtick.color": gray,
        "ytick.color": gray,
        "pdf.fonttype": 42,
    }
)
idx = np.random.default_rng(70811).integers(16, size=(5000, 16))


def layout(title, a, b):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.95))
    fig.subplots_adjust(left=0.095, right=0.97, top=0.76, bottom=0.23, wspace=0.33)
    fig.text(0.035, 0.91, title, weight="bold", fontsize=14)
    for ax, t in zip(axes, [a, b]):
        ax.set_title(t, loc="left", pad=8)
        ax.grid(axis="y", alpha=0.19)
        ax.set_axisbelow(True)
    return axes


def save(tag, detail):
    plt.gcf().text(
        0.035,
        0.026,
        "16 paired seeds  /  L20Y GPU 0 + CPU  /  " + detail,
        fontsize=8.6,
        color=gray,
    )
    for ext in ["pdf", "png"]:
        plt.savefig(F / (tag + "." + ext), dpi=185, bbox_inches="tight")
    plt.close()


def band(ax, x, y, color, name):
    y = np.asarray(y)
    a, b = np.quantile(y[idx].mean(1), [0.025, 0.975], axis=0)
    ax.plot(x, y.mean(0), color=color, label=name, lw=2)
    ax.fill_between(x, a, b, color=color, alpha=0.13)


def dots(ax, vals, labels, c):
    ax.axhline(0, c=gray, lw=0.8, ls="--")
    for j, (v, color) in enumerate(zip(vals, c)):
        v = np.asarray(v)
        lo, hi = np.quantile(v[idx].mean(1), [0.025, 0.975])
        ax.plot([j, j], [lo, hi], lw=2, c=color)
        ax.plot(j, v.mean(), "o", color=color, ms=7)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlim(-0.55, len(labels) - 0.45)


def wide(table, v, x="method"):
    return table.pivot(index="seed", columns=x, values=v)


def run():
    g = read("geometry").query("case=='scarce'")
    t = read("stability")
    a, b = layout(
        "01   The retained dimensions carry little arm predictability",
        "A   Protected cross-moment deletion",
        "B   Arm signal available for subtraction",
    )
    labels = ["CPA", "Random", "State", "Effect", "Joint"]
    keys = ["ordinary", "random", "state", "effect", "joint"]
    colors = [gray, gray, blue, blue, teal]
    for ax, v in [(a, wide(g, "deletion")), (b, wide(read("energy"), "retained"))]:
        dots(ax, [v[k] for k in keys], labels, colors)
    a.set_ylabel("Held-out Frobenius norm")
    b.set_ylabel("Share of history-predicted arm energy")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    save(
        "01_geometry",
        "10 preceding actions  /  B uses fit data  /  95% seed bootstrap intervals",
    )
    a, b = layout(
        "02   Removing two directions brings the gradient close to H1",
        "A   Direct gradient similarity",
        "B   Stability across episode splits",
    )
    for name, col, title in [
        ("cos_h1", teal, "H1"),
        ("cos_ordinary", blue, "Ordinary CPA"),
    ]:
        band(a, range(7), wide(t, name, "removed"), col, title)
    a.legend(loc="center right")
    a.set(xlabel="History directions removed", ylabel="Cosine similarity")
    band(b, range(1, 7), wide(t, "angle", "removed").iloc[:, 1:], red, "Angle")
    b.set(
        xlabel="History directions removed",
        ylabel="Largest principal angle (degrees)",
        ylim=(0, 92),
    )
    save(
        "02_gradient",
        "exploratory rank sweep  /  95% seed bootstrap intervals  /  six removed in primary test",
    )
    d = read("steps")
    a, b = layout(
        "03   Object readout improves more reliably than effect prediction",
        "A   All 16 paired outcomes",
        "B   Object gain over each control",
    )
    obj, effect = wide(d, "obj"), wide(d, "effect")
    x = (obj.program - obj.dense) * 1e3
    y = (effect.program - effect.dense) * 1e6
    a.axhline(0, c=gray, lw=0.8)
    a.axvline(0, c=gray, lw=0.8)
    act = d.query("method=='program'").chosen.to_numpy()
    a.scatter(x[act], y[act], c=np.where(y[act] > 0, teal, red))
    a.scatter([0], [0], facecolor="white", edgecolor=ink, s=45)
    a.text(0.53, 0.93, "6 fallbacks at zero", transform=a.transAxes, fontsize=9)
    a.set(
        xlabel="Extra object R² (× 10⁻³)",
        ylabel="Extra response risk reduction (× 10⁻⁶)",
    )
    dots(
        b,
        [
            x,
            1e3 * (obj.program - obj.simple),
            1e3 * (obj.matched_program - obj.matched_simple),
        ],
        ["Dense", "Simple", "Equal length"],
        [teal, blue, red],
    )
    b.set_ylabel("Additional object R² (× 10⁻³)")
    save(
        "03_step",
        "A uses dense control  /  B shows paired 95% intervals  /  10 accepted proposals",
    )
    f = read("forecast").query("model=='C10'")
    h = read("horizon").query("model=='C10'")
    a, b = layout(
        "04   Average forecast gains leave contact uncertain",
        "A   Errors relative to direct",
        "B   Contact ranking across the rollout",
    )
    keys = ["interaction", "weighted", "signed"]
    for j, name in enumerate(["error", "contact"]):
        v = wide(f, name)
        for k, method in enumerate(keys):
            x = (v[method] - v.direct).values
            lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
            c = [gray, blue, teal][k]
            a.vlines(j + 0.15 * (k - 1), lo, hi, color=c, lw=2)
            a.plot(
                j + 0.15 * (k - 1),
                x.mean(),
                "o",
                color=c,
                label=method if j == 0 else None,
            )
    a.axhline(0, c=gray, ls="--", lw=0.9)
    a.set(
        xticks=[0, 1],
        xticklabels=["All", "Contact"],
        ylabel="Endpoint error difference",
        xlim=(-0.45, 1.45),
    )
    a.legend(loc="upper center", fontsize=8)
    for method, col in [("weighted", blue), ("signed", teal)]:
        band(b, range(1, 6), wide(h[h.method == method], "ap", "horizon"), col, method)
    b.axhline(h.rate.mean(), ls="--", color=gray, label="prevalence")
    b.set(xlabel="Command index", ylabel="Average precision", xticks=range(1, 6))
    b.legend()
    save(
        "04_forecast",
        "width 64  /  400 updates per stage  /  C10 codes  /  95% bootstrap intervals",
    )
    p = read("policy")
    bal = p.query("model=='C10' and panel=='balanced'")
    diag = read("diagnostics").query("model=='C10' and panel=='balanced'")
    a, b = layout(
        "05   The cost head often picks the same action for opposite goals",
        "A   Choice unchanged after goal reversal",
        "B   Predicted and physical rank agreement",
    )
    for ax, metric in [(a, "same_goal_choice"), (b, "spearman")]:
        v = wide(diag, metric)
        dots(
            ax,
            [v[k] for k in ["direct", "signed", "joint", "direct_cost"]],
            ["Direct", "Signed", "Signed\n+ cost", "Direct\n+ cost"],
            [blue, teal, red, gray],
        )
    a.set_ylabel("Share of balanced tasks")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_ylabel("Mean within-bank Spearman ρ")
    save(
        "05_mirror",
        "32 actions per bank  /  128 reference futures  /  95% seed bootstrap intervals",
    )
    a, b = layout(
        "06   Ranking quality and movement must be checked together",
        "A   Reachability after ranking",
        "B   Arm travel and physical regret",
    )
    r = read("ranks").query("model=='C10' and panel=='balanced'")
    for m, c, l in [
        ("whole", gray, "Whole"),
        ("signed", teal, "Signed"),
        ("joint", red, "Signed + cost"),
        ("direct", blue, "Direct"),
    ]:
        v = wide(r[r.method == m], "coverage", "rank")
        band(a, v.columns, v, c, l)
    a.axvline(4, ls="--", color=gray, ymax=0.39)
    a.set(
        xlabel="Candidates kept",
        ylabel="Banks with a success",
        xticks=[1, 4, 8, 16, 24, 32],
    )
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(loc="upper left", fontsize=8.5)
    for m, c, l in [
        ("whole", gray, "Whole"),
        ("short", blue, "Top 4"),
        ("movement", gray, "Motion"),
        ("signed", teal, "Signed"),
        ("joint", red, "+ Cost"),
        ("direct", blue, "Direct"),
    ]:
        v = bal[bal.method == m]
        x, y = v.movement, v.regret
        b.errorbar(x.mean(), y.mean(), xerr=x.sem(), yerr=y.sem(), color=c, marker="o")
        b.annotate(
            l,
            (x.mean(), y.mean()),
            xytext=(6 if m not in ["signed", "direct"] else -36, 5),
            textcoords="offset points",
            fontsize=9,
        )
    b.set(
        xlabel="Mean arm travel", ylabel="Regret (lower is better)", ylim=(0.23, 0.369)
    )
    save(
        "06_decision",
        "96 balanced banks per seed  /  A shows 95% intervals  /  B shows ±1 SE",
    )
    a, b = layout(
        "07   Matched H1 and CPA show similar downstream effects",
        "A   Regret changes from direct",
        "B   Signed plus cost versus direct",
    )
    v = bal.pivot(index="seed", columns="method", values="regret")
    w = wide(p.query("model=='H10' and panel=='balanced'"), "regret")
    c = v.joint - v.direct
    u = w.joint - w.direct
    dots(a, [u, c, c - u], ["H1", "CPA", "CPA − H1"], [blue, teal, gray])
    a.set_ylabel("Balanced regret difference")
    g = read("flips").query(
        "panel=='balanced' and method=='joint' and model=='C10' and base=='direct'"
    )
    b.bar(range(16), g.won, color=teal, label="New hits")
    b.bar(range(16), -g.lost, color=red, label="Lost hits")
    b.axhline(0, c=ink, lw=0.8)
    b.set(
        xlabel="Seed minus 11200",
        ylabel="Paired success flips per 96 tasks",
        xticks=range(0, 16, 3),
        ylim=(-g.lost.max() - 1, g.won.max() + 2),
    )
    b.legend(ncol=2, loc="upper center")
    save(
        "07_match",
        "frozen encoders  /  A shows paired 95% intervals  /  B shows all seeds",
    )


if __name__ == "__main__":
    run()
