"""Rebuild all review panels from per-seed records and frozen contrasts."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from .design import D, E

F = D / "figures"
F.mkdir(exist_ok=True)
teal, navy, orange, blue, gray = "#00796D", "#192F46", "#BB552B", "#4968B0", "#637387"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelcolor": navy,
        "text.color": navy,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.edgecolor": "#ACBAC6",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.titlesize": 11,
        "legend.frameon": False,
        "legend.fontsize": 9,
    }
)
df = pd.read_csv(E / "endpoints.csv")
c = pd.read_csv(E / "curves.csv")
p = df.query("case=='scarce'")
q = c.query("case=='scarce'")
a = pd.read_csv(E / "audit.csv")
eff = pd.read_csv(E / "effects.csv")
fr = pd.read_csv(E / "frontier.csv")
C = "CheckCPA"
names = {
    C: "Checked CPA",
    "All": "Full scores",
    "H1": "H1",
    "ExtraH1": "Clock H1",
    "CheckResCPA": "Residual CPA",
    "CheckResH1": "Residual H1",
    "DualTightCPA": "Tight dual",
    "DualCPA": "Dual .030",
    "CheckShuffle": "Shuffled",
    "CheckH1": "Checked H1",
    "ExactCPA": "Exact CPA",
    "ExactH1": "Exact H1",
    "SV": "SVReg",
    "Shuffle": "Raw shuffle",
}


def canvas(title, sub):
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.45))
    fig.subplots_adjust(
        left=0.119, right=0.97, top=0.84, bottom=0.13, hspace=0.58, wspace=0.42
    )
    fig.text(0.045, 0.949, title, fontsize=17, weight="bold")
    fig.text(0.045, 0.908, sub, fontsize=10, color=gray)
    for b in ax.flat:
        b.set_axisbelow(True)
        b.grid(axis="y", lw=0.6, color="#DFE6EB")
        b.xaxis.set_major_locator(MaxNLocator(6))
        b.yaxis.set_major_locator(MaxNLocator(5))
        b.tick_params(labelsize=9)
    return fig, ax.flat


def finish(fig, key, note):
    fig.text(0.045, 0.027, note, fontsize=8.8, color=gray)
    for ext in ("pdf", "png"):
        fig.savefig(F / (key + "." + ext), dpi=200)
    plt.close(fig)


def dotplot(ax, labels, mid, lo, hi, colors):
    ax.axvline(0, color=gray, lw=1, ls="--")
    for j, (m, left, h, col) in enumerate(zip(mid, lo, hi, colors)):
        ax.plot([left, h], [j, j], lw=2, color=col)
        ax.scatter(m, j, s=27, c=col, zorder=4)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x", lw=0.6, color="#DFE6EB")


def line(ax, d, key, methods):
    for m, color in methods:
        g = d[d.method == m].groupby("step")[key]
        avg = g.mean()
        s = g.sem() * 1.96
        ax.fill_between(
            avg.index, avg - s, avg + s, color=color, alpha=0.13, linewidth=0
        )
        ax.plot(avg.index, avg, color=color, lw=1.8, marker=".", label=names.get(m, m))
    ax.set_xlabel("Continuation updates")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.32 * (hi - lo))
    ax.legend(loc="upper right", ncol=2, handlelength=1.3, columnspacing=0.7)


def allocation():
    fig, (b, d, e, f) = canvas(
        "How much object information survives at similar arm readout?",
        "Width 3   /   128 paired seeds   /   450 updates after the common prefix   /   12 fit and 12 test episodes",
    )
    b.set_title("a   Allocation across objectives")
    for m, col, offset in [
        ("CPA", orange, (7, -6)),
        ("Light06", gray, (7, 1)),
        ("Light03", gray, (-61, 10)),
        ("Slow", gray, (-45, 6)),
        ("H1", navy, (-5, -17)),
        (C, teal, (-90, -6)),
    ]:
        x = p[p.method == m][["arm", "obj"]]
        b.errorbar(
            *x.mean(),
            xerr=1.96 * x.arm.sem(),
            yerr=1.96 * x.obj.sem(),
            fmt="o",
            c=col,
            ms=5
        )
        b.annotate(
            names.get(m, m),
            x.mean(),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
            color=col,
        )
    b.set(xlabel="Arm R²", ylabel="Object R²", ylim=(0.27, 1.02), xlim=(0.44, 1.04))
    d.set_title("b   Matched by validation arm floor")
    for label, col, n in [
        ("candidate", teal, "Checked"),
        ("all", orange, "Full"),
        ("residual", navy, "Residual H1"),
    ]:
        h = fr.query("kind=='weights' and policy==@label and supported==1")
        d.fill_between(h.floor, h.obj_lo, h.obj_hi, color=col, alpha=0.10)
        d.plot(h.floor, h.obj, color=col, label=n, marker=".", lw=1.6)
    d.axvline(0.965, color=gray, ls="--", lw=1)
    d.set(xlabel="Validation arm R² target", ylabel="Test object R²")
    d.set_ylim(top=0.50)
    d.legend(ncol=3, loc="upper right", columnspacing=0.8, handlelength=1.0)
    e.set_title("c   Paired object gain at .965")
    g = fr.query("kind=='weights' and floor==.965 and policy!='candidate'")
    labels = dict(
        all="Full",
        residual="Residual H1",
        H1="H1",
        protected="Checked H1",
        light="Light CPA",
        dual="Dual",
        resCPA="Residual CPA",
    )
    dotplot(
        e,
        [labels[m] for m in g.policy],
        g.obj_d,
        g.obj_l,
        g.obj_h,
        [orange if m == "all" else teal for m in g.policy],
    )
    e.set_xlabel("Checked policy − comparator (R²)")
    f.set_title("d   Realized retention and rollout")
    for label, col, marker in [
        ("candidate", teal, "o"),
        ("all", orange, "s"),
        ("residual", navy, "^"),
    ]:
        h = fr.query("kind=='weights' and policy==@label and supported==1")
        f.plot(h.arm, h.pred5, color=col, marker=marker, ms=3, lw=1.5)
        r = h[h.floor == 0.965].iloc[0]
        f.errorbar(
            r.arm,
            r.pred5,
            xerr=[[r.arm - r.arm_lo], [r.arm_hi - r.arm]],
            yerr=[[r.pred5 - r.pred5_lo], [r.pred5_hi - r.pred5]],
            fmt=marker,
            color=col,
        )
    f.set(xlabel="Realized test arm R²", ylabel="Five-step object R²")
    finish(
        fig,
        "frontier",
        "GPU 0  ·  a, b, d show 95% mean uncertainty. c uses seven Bonferroni intervals. Colors in d follow b. No extrapolation to .99.",
    )


def reliability():
    fig, (b, d, e, f) = canvas(
        "Preservation depends on the budget and the environment",
        "Worst teacher direction   /   decoder and intercept fixed before evaluation   /   one independent audit per training seed",
    )
    b.set_title("a   Calibration at the original budget")
    u = df[df.case == "cal"]
    b.scatter(
        np.arange(1, len(u) + 1), u.held, c=np.where(u.held > 0.03, orange, teal), s=23
    )
    b.axhline(0.03, ls="--", color=navy, lw=1, label=".030 limit")
    b.plot(np.arange(1, len(u) + 1), u.train, color=gray, lw=1, label="Train maximum")
    b.set(xlabel="Calibration seed index", ylabel="Spectral error")
    b.set_ylim(bottom=0.003)
    b.legend(loc="lower left", ncol=2)
    d.set_title("b   Confirmation at width three")
    for m, col in [("DualCPA", orange), ("DualTightCPA", blue), (C, teal)]:
        v = p[p.method == m]
        d.plot(
            np.sort(v.held),
            np.arange(1, len(v) + 1) / len(v),
            lw=1.8,
            color=col,
            label=names[m],
        )
    d.axvline(0.03, color=navy, ls="--", lw=1)
    d.set(xlabel="Held-out spectral error", ylabel="Cumulative fraction")
    d.legend(loc="lower right")
    e.set_title("c   What changed during training?")
    line(e, q, "train", [(C, teal), ("DualTightCPA", blue), ("DualCPA", orange)])
    e.axhline(0.015, color=gray, ls=":", lw=1)
    e.set_ylabel("Max error over training folds")
    f.set_title("d   Stalls under persistent distraction")
    g = df.query("case=='background' and method=='CheckCPA'")
    f.scatter(
        100 * g.reject,
        g.held,
        c=np.where(g.stalled == 1, orange, teal),
        s=14,
        alpha=0.72,
    )
    f.axhline(0.03, color=gray, lw=1, ls="--")
    f.axvline(5, color=gray, lw=1, ls=":")
    f.set(xlabel="Fully rejected updates (%)", ylabel="Held-out spectral error")
    finish(
        fig,
        "reliability",
        "GPU 0  ·  a shows 32 seeds. b–d use 128 each. Bands show ±1.96 SE. Dashed limit .030. Dotted lines show .015 training and 5% stalls.",
    )


def mechanisms():
    fig, (b, d, e, f) = canvas(
        "An aligned residual can still leave object information inaccessible",
        "Width 3   /   two selected teacher scores   /   one residual direction   /   128 paired training seeds",
    )
    ms = [("H1", navy), (C, teal), ("ExactCPA", orange)]
    b.set_title("a   Distance to the leading mode")
    z = q.copy()
    z["gap"] = z.cpa_top - z.cpa_rho
    line(b, z, "gap", ms)
    b.set_ylabel("Top eigenvalue − Rayleigh score")
    d.set_title("b   Object access at the same updates")
    line(d, z, "obj", ms)
    d.set_ylabel("Test object R²")
    e.set_title("c   Object effects of individual changes")
    g = eff.query("case=='ablation' and metric=='obj'").set_index("ref")
    keys = [
        "exact",
        "res_h1",
        "res_history",
        "dual_residual",
        "checked_residual",
        "interaction",
    ]
    v = g.loc[keys]
    dotplot(
        e,
        [
            "Exact CPA−H1",
            "Res. CPA−H1",
            "Res.−shuffle",
            "Deflate dual",
            "Deflate check",
            "Interaction",
        ],
        v.delta,
        v.lo,
        v.hi,
        [teal, teal, teal, orange, orange, navy],
    )
    e.set_xlabel("Paired difference in object R²")
    f.set_title("d   Independent 256-episode evaluation")
    order = ["old", "12", "64", "256", "oracle"]
    ae = pd.read_csv(E / "audit_effects.csv")
    for m, col, off in [("H1", navy, -0.09), ("All", orange, 0.09)]:
        g = ae.query("ref==@m and metric=='obj'").set_index("fit").loc[order]
        f.errorbar(
            np.arange(5) + off,
            g.delta,
            yerr=[g.delta - g.lo, g.hi - g.delta],
            fmt="o",
            color=col,
            label="vs " + names[m],
            capsize=3,
        )
    f.axhline(0, ls="--", lw=1, color=gray)
    f.set_xticks(range(5), ["Old 12", "12", "64", "256", "Oracle"])
    f.set(xlabel="Probe-fit episodes", ylabel="Checked CPA gain (R²)")
    f.legend(ncol=2, loc="best")
    finish(
        fig,
        "mechanism",
        "GPU 0  ·  Bands show ±1.96 SE. Bars show paired 95% bootstrap intervals. Oracle refits on evaluation labels. Interaction is checked minus dual.",
    )


def transfer():
    fig, (b, d, e, f) = canvas(
        "Readability, prediction and recovery are distinct endpoints",
        "Checked CPA minus continued H1   /   actual commands for five steps   /   held-out linear object probe",
    )
    for ax, k, title in [
        (b, "pred5", "a   Five-step object prediction"),
        (d, "geometry", "b   Arm distance correlation"),
    ]:
        g = (
            eff.query(
                "case in ['scarce','joint','easy','background'] and ref=='H1' and metric==@k"
            )
            .set_index("case")
            .loc[["scarce", "joint", "easy", "background"]]
        )
        dotplot(
            ax,
            ["Width 3", "Width 4", "Width 6", "Persistent 4"],
            g.delta,
            g.lo,
            g.hi,
            [teal, gray, gray, orange],
        )
        ax.set_title(title)
        ax.set_xlabel("Paired change in " + ("R²" if k == "pred5" else "Spearman ρ"))
    for ax, key, title in [
        (e, "archive", "c   Archive donors, n = 68"),
        (f, "fresh", "d   Second bank, n = 40"),
    ]:
        g = c.query("case==@key and step<=100")
        line(
            ax,
            g,
            "deficit",
            [("CheckH1", navy), (C, teal), ("SV", gray), ("All", orange)],
        )
        ax.set_title(title)
        ax.set_ylabel("Validation joint deficit")
        ax.set_ylim(bottom=-0.02, top=0.51)
    finish(
        fig,
        "transfer",
        "GPU 0  ·  a, b show 128 pairs and 95% bootstrap intervals. c, d show ±1.96 SE. Full-score curves include only 55 and 35 feasible starts.",
    )


if __name__ == "__main__":
    allocation()
    reliability()
    mechanisms()
    transfer()
