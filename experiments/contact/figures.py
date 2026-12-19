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


def run():
    d = read("steps").query("mode=='adam'")
    a, b = layout(
        "01   The verified step improves the response proxy at a cost",
        "A   Exact preservation check",
        "B   Paired change from dense search",
    )
    for m, c in [("half", gray), ("dense", blue), ("program", teal)]:
        q = d[d.method == m]
        a.scatter((0.015 - q.guard) * 1e3, q.risk * 1e6, color=c, alpha=0.7, label=m)
    a.set(xlabel="Guard slack (× 10⁻³)", ylabel="Response risk reduction (× 10⁻⁶)")
    a.legend()
    a.axhline(0, color=gray, lw=0.7)
    v = d.pivot(index="seed", columns="method")
    x = (v.risk.program - v.risk.dense) * 1e6
    y = (v.obj.program - v.obj.dense) * 1e3
    b.axhline(0, c=gray, lw=0.8)
    b.axvline(0, c=gray, lw=0.8)
    b.scatter(x, y, c=np.where(y < 0, red, teal))
    b.set(
        xlabel="Additional risk reduction (× 10⁻⁶)",
        ylabel="Additional object R² (× 10⁻³)",
    )
    save(
        "01_step",
        "Adam step 450  /  guard ≤ .015  /  each point is one seed, including the fallback",
    )
    r = read("risk")
    a, b = layout(
        "02   Compression loses part of a small predictive signal",
        "A   Gain over constant, standard dynamics",
        "B   Which subspace does the filter select?",
    )
    t = r.query("case=='scarce'").pivot(index="seed", columns="model", values="risk")
    k = ["full", "interaction", "latent", "H10", "shift"]
    dots(
        a,
        [(t.constant - t[m]) * 1e3 for m in k],
        ["8 PCs", "Inter.", "CPA", "H1", "Shift"],
        [teal, blue, blue, gray, red],
    )
    a.set_ylabel("Response risk reduction (× 10⁻³)")
    g = r.query("model=='full'")
    for j, (name, c) in enumerate([("obj", teal), ("arm", red)]):
        for i, case in enumerate(["scarce", "gain", "slow", "matched"]):
            y = g[g.case == case][name].values
            b.scatter(np.full(16, i + (j - 0.5) * 0.22), y, alpha=0.32, color=c, s=16)
            b.plot(
                i + (j - 0.5) * 0.22,
                y.mean(),
                "_",
                c=c,
                ms=13,
                mew=3,
                label=name if i == 0 else None,
            )
    b.set_xticks(range(4), ["Standard", "Gain", "Second", "Matched"])
    b.set_ylabel("Subspace overlap (fraction)")
    b.legend(loc="center", ncol=2)
    save(
        "02_signal",
        "quadratic ridge  /  A shows 95% bootstrap intervals  /  B shows seeds and means",
    )
    h = read("horizon").query("model=='C10'")
    a, b = layout(
        "03   Large predicted effects seldom identify contact",
        "A   Contact ranking by horizon",
        "B   Weighted forecast by strength decile",
    )
    for key, c in [("weighted", teal), ("uniform", blue), ("sampled", red)]:
        q = h[h.method == key].groupby(["seed", "horizon"]).ap.mean().unstack()
        band(a, q.columns, q, c, key)
    q = h.query("method=='weighted'")
    base = q.rate.mean()
    a.axhline(base, color=gray, ls="--", label="prevalence")
    a.set(xticks=range(1, 6), xlabel="Command index", ylabel="Average precision")
    a.legend(ncol=2, fontsize=8)
    for j, c in [(1, teal), (5, red)]:
        v = q[q.horizon == j].pivot(index="seed", columns="bin", values="rate")
        band(b, v.columns, v, c, f"command {j}")
    b.axhline(base, color=gray, ls="--")
    b.legend()
    b.set(
        xlabel="Predicted norm decile (low to high)",
        ylabel="Empirical contact frequency",
        xticks=[1, 3, 5, 7, 10],
    )
    save(
        "03_contact",
        "400 updates  /  2,048 audit windows per seed  /  95% bootstrap intervals",
    )
    a, b = layout(
        "04   Historical acquisition and the new one-step test",
        "A   Archived trajectories only",
        "B   New step versus zero",
    )
    old = pd.read_csv(E.parents[1] / "rank/evidence/scarce_11200_dev_curves.csv")
    for key, c in [("C10", teal), ("H10", blue)]:
        t = old[old.method == key].pivot(index="seed", columns="step", values="obj")
        band(a, t.columns, t, c, key)
    a.axvline(150, color=gray, ls="--")
    a.set(xlabel="Training step (prefix ends at 150)", ylabel="Held-out object R²")
    a.legend()
    dots(
        b,
        [
            d.pivot(index="seed", columns="method", values="obj")[j] * 1e3
            for j in ["half", "dense", "program", "equal_program"]
        ],
        ["Half", "Dense", "Program", "Equal"],
        [gray, blue, red, red],
    )
    b.set_ylabel("Object R² change (× 10⁻³)")
    save(
        "04_acquisition",
        "95% intervals  /  width 3, n = 16 throughout  /  width 4 recovery donors enrolled = 0",
    )
    a, b = layout(
        "05   Reachable successes and rank calibration",
        "A   Bank coverage by shortlist size",
        "B   Weighted forecast success probability",
    )
    t = read("ranks").query("model=='C10' and panel=='balanced'")
    for m, c in [("whole", gray), ("direct", blue), ("weighted", teal)]:
        q = t[t.method == m].pivot(index="seed", columns="rank", values="coverage")
        band(a, q.columns, q, c, m)
    a.legend()
    a.axvline(4, color=gray, ls="--")
    a.set(
        xlabel="Candidates retained",
        ylabel="At least one success",
        xticks=[1, 4, 8, 16, 24, 32],
    )
    for k, c in [("prob", teal), ("truth", red)]:
        q = t[t.method == "weighted"].pivot(index="seed", columns="rank", values=k)
        band(b, q.columns, q, c, "forecast" if k == "prob" else "simulator")
    b.set(
        xlabel="Candidate rank (1 is selected)",
        ylabel="Success probability",
        xticks=[1, 4, 8, 16, 24, 32],
    )
    for ax in (a, b):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    b.legend()
    save(
        "05_rank",
        "96 balanced banks per seed  /  128 simulator futures  /  95% bootstrap intervals",
    )
    p = read("policy").query("panel=='balanced'")
    a, b = layout(
        "06   The frozen comparison shows no CPA-specific gain",
        "A   Regret relative to direct forecast",
        "B   Arm movement relative to direct",
    )
    for ax, key in [(a, "regret"), (b, "movement")]:
        t = p.pivot(index="seed", columns=["model", "method"], values=key)
        c = t["C10", "weighted"] - t["C10", "direct"]
        h = t["H10", "weighted"] - t["H10", "direct"]
        dots(ax, [h, c, c - h], ["H1", "CPA", "CPA − H1"], [blue, teal, gray])
        ax.set_ylabel("Difference (distance units)")
    save(
        "06_contrasts",
        "weighted minus direct  /  95% paired intervals  /  joint optimizer factorial withheld",
    )
    a, b = layout(
        "07   Better average forecasts can still select worse actions",
        "A   Success flips versus direct",
        "B   Start substitution sensitivity",
    )
    t = read("flips").query("model=='C10' and panel=='balanced' and control=='direct'")
    a.bar(range(16), t.gain, color=teal, label="new successes")
    a.bar(range(16), -t.loss, color=red, label="lost successes")
    a.axhline(0, color=ink, lw=0.8)
    a.legend(ncol=2, fontsize=8, loc="upper center")
    a.set(
        ylim=(-max(t.loss) - 0.5, max(t.gain) + 1.9),
        xlabel="Seed minus 11200",
        ylabel="Tasks out of 96",
        xticks=[0, 3, 6, 9, 12, 15],
    )
    t = read("substitute").query("model=='C10' and panel=='balanced'")
    for k, c in [("direct", blue), ("weighted", teal)]:
        for j, m in enumerate(["code", "observed"]):
            q = t[(t.method == k) & (t.start == m)]
            x, y = q.error.mean(), q.regret.mean()
            b.errorbar(
                x,
                y,
                xerr=1.96 * q.error.sem(),
                yerr=1.96 * q.regret.sem(),
                marker="os"[j],
                color=c,
                label=k if not j else None,
            )
    b.set(xlabel="Average endpoint error", ylabel="Selected physical regret")
    b.legend(loc="upper left")
    save(
        "07_flips",
        "B shows mean ± 1.96 SE  /  circles use code, squares use observation  /  exploratory",
    )


if __name__ == "__main__":
    run()
