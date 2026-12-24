"""Render the four main figures and a paired appendix directly from the archived tables."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

ROOT = Path("docs/mh_peira/correspondence")
DEST = ROOT / "figures"
DEST.mkdir(exist_ok=True)


def read(n):
    return pd.read_csv(ROOT / (n + ".csv"))


ink = "#172D43"
muted = "#52667B"
teal = "#00796D"
gold = "#BC5516"
blue = "#3658B6"
purple = "#82569B"
color = dict(A=muted, H=teal, M=purple, E=blue, C=gold, L=teal, S=purple)
name = dict(
    A="SVReg", H="H1", M="MH", E="Early H1", C="Shuffled", L="Late H1", S="Slow"
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#B9C6CF",
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "svg.fonttype": "none",
        "svg.hashsalt": "Cube",
    }
)


def canvas(title, sub, w=12, h=4.8, rows=1, cols=3, space=0.32):
    f, axes = plt.subplots(rows, cols, figsize=(w, h))
    f.subplots_adjust(
        left=0.078,
        right=0.977,
        bottom=0.78 / h,
        top=1 - 1.39 / h,
        wspace=space,
        hspace=0.62,
    )
    f.text(0.04, 1 - 0.38 / h, title, fontsize=17, weight="bold")
    f.text(0.04, 1 - 0.71 / h, sub, color=muted, fontsize=10.6)
    for ax in np.ravel(axes):
        ax.grid(axis="y", color="#E0E7EB", lw=0.8)
    return f, axes


def title(a, t):
    a.set_title(t, loc="left", pad=12)


def save(f, n):
    f.savefig(DEST / (n + ".png"), dpi=165)
    f.savefig(DEST / (n + ".svg"), metadata={"Date": None})
    svg = DEST / (n + ".svg")
    svg.write_text("\n".join(l.rstrip() for l in svg.read_text().splitlines()) + "\n")
    plt.close(f)


def curve(ax, d, x, y, arms):
    for k in arms:
        a = d[d.arm == k].pivot(index="seed", columns=x, values=y)
        b = a.values[
            np.random.default_rng(24681).integers(len(a), size=(10000, len(a)))
        ].mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        ax.fill_between(a.columns, lo, hi, color=color[k], alpha=0.105, lw=0)
        ax.plot(
            a.columns,
            a.mean(),
            color=color[k],
            lw=2.1,
            label=name[k],
            ls="--" if k == "M" else "-",
        )
    ax.axhline(0.7, ls=":", lw=1, color=ink)
    ax.set_ylim(-0.13, 1.055)
    ax.set_yticks([0, 0.35, 0.70, 1])
    ax.margins(x=0.02)
    ax.legend(frameon=False, loc="lower right", ncol=1, fontsize=9, handlelength=1.5)


def histories():
    f, (a, b, c) = canvas(
        "01    Which factor becomes difficult to read?",
        "Mean validation R² with pointwise 95% seed intervals. The dotted line marks the 0.70 threshold. Each panel uses a separate cohort.",
        h=5.25,
    )
    title(a, "a    Synthetic object  ·  68 donors")
    curve(a, read("../cross_study/synthetic_curves"), "step", "object_r2", "AH")
    a.set(
        xlabel="Updates after intervention",
        ylabel="Probe R²",
        xticks=[0, 500, 1000, 1500, 2000],
    )
    title(b, "b    PushT pusher  ·  10 seeds")
    curve(b, read("../gate2a4/curves"), "pct", "agent", "AE")
    b.set(xlabel="Training completed (%)")
    title(c, "c    Cube height  ·  12 seeds")
    d = read("../cube/curves").query("split=='val'")
    curve(c, d, "pct", "Z_height", "AES")
    c.set(xlabel="Training completed (%)")
    save(f, "01_histories")


def theory():
    f, (a, b, c) = canvas(
        "02    When does adding a missing direction lower the energy?",
        "Left shows an independent population mode. Center and right use the 68 selected synthetic donors. H1 and MH finish near ceiling.",
        h=5.05,
    )
    title(a, "a    One unused coordinate")
    e = np.linspace(0, 0.5, 150)
    for p, col in [(0, muted), (0.2, gold), (0.995, teal)]:
        a.plot(
            e,
            0.1 * e**2 - p * e**2 / (0.1 + 2 * e**2),
            color=col,
            lw=2.1,
            label="ρ = " + str(p),
        )
    a.set(xlabel="Amplitude ε", ylabel="Change in exact H1 energy")
    a.legend(frameon=False, loc="lower left", fontsize=9)
    title(b, "b    Test object readout")
    d = read("../cross_study/synthetic")
    for j, k in enumerate("AHM"):
        v = d[d.arm == k].object_r2
        b.scatter(
            j + np.random.default_rng(17).uniform(-0.16, 0.16, len(v)),
            v,
            s=13,
            c=color[k],
            alpha=0.65,
            linewidths=0,
        )
        b.plot([j - 0.23, j + 0.23], [v.mean()] * 2, lw=2.4, color=ink)
        b.text(
            j,
            1.1,
            str(int(d[d.arm == k].joint.sum())) + "/68",
            ha="center",
            weight="bold",
            color=color[k],
        )
    b.axhline(0.7, color=ink, ls=":", lw=1)
    b.set(
        xticks=range(3),
        xticklabels=[name[k] for k in "AHM"],
        ylabel="Object R²",
        xlabel="Counts require both factors",
        ylim=(min(0, d.object_r2.min()) - 0.07, 1.24),
    )
    title(c, "c    Weakest lagged mode")
    for k in "AHM":
        v = read("../cross_study/lag_summary").query("arm==@k")
        c.plot(
            range(4),
            v.eig1,
            ls="--" if k == "M" else "-",
            lw=2,
            marker="o" if k != "M" else "x",
            color=color[k],
            label=name[k],
        )
    c.set(
        xticks=range(4),
        xticklabels=[1, 2, 4, 8],
        xlabel="Lag (steps)",
        ylabel="Mean smallest eigenvalue",
        ylim=(0, 1.06),
    )
    c.legend(frameon=False, fontsize=9, loc="center left")
    save(f, "02_modes")


def forest(a, m, titletext, xlabel, scale):
    d = read("effects")
    title(a, titletext)
    a.axvline(0, color=ink, ls=":", lw=1)
    for i, (k, col) in enumerate([("LC", teal), ("LA", blue), ("CA", gold)]):
        v = d[(d.metric == m) & (d.contrast == k)].iloc[0]
        a.plot(scale * np.array([v.lower, v.upper]), [2 - i] * 2, c=col, lw=2.5)
        a.scatter(scale * v["mean"], 2 - i, color=col, s=55, zorder=3)
    a.set(
        yticks=[2, 1, 0],
        yticklabels=["L − C", "L − A", "C − A"],
        ylim=(-0.48, 2.48),
        xlabel=xlabel,
    )
    a.margins(x=0.13)


def pairing():
    f, ax = canvas(
        "03    Correct pairing helps raw height more than conditional height",
        "L pairs adjacent frames. C shuffles futures at fixed time. A continues SVReg. Lines show paired 95% seed intervals across 12 parents.",
        h=8,
        rows=2,
    )
    forest(ax[0, 0], "Z_height", "a    Raw height", "Δ R²  ·  higher is better", 1)
    forest(
        ax[0, 1],
        "Z_beyond_arm",
        "b    Beyond time and gripper",
        "Δ residual variance (pp)",
        100,
    )
    forest(
        ax[0, 2],
        "Z_cube_error",
        "c    Controlled cube motion",
        "Δ error  ·  lower is better",
        1,
    )
    d = read("pairs").query("contrast=='LC'")
    a, b, c = ax[1]
    title(a, "d    Individual parents")
    for v in d.itertuples():
        a.scatter(
            100 * v.Z_beyond_arm,
            -v.Z_cube_error,
            color=teal if v.Z_beyond_arm > 0 and v.Z_cube_error < 0 else muted,
            s=28,
        )
        a.annotate(
            str(v.seed)[-2:],
            (100 * v.Z_beyond_arm, -v.Z_cube_error),
            xytext={
                4306: (-10, 6),
                4311: (-8, -10),
                4307: (4, -8),
                4301: (-12, -5),
                4303: (4, 7),
                4309: (3, 5),
            }.get(v.seed, (3, 4)),
            textcoords="offset points",
            fontsize=8,
        )
    a.axhline(0, ls=":", color=ink, lw=1)
    a.axvline(0, ls=":", color=ink, lw=1)
    a.margins(x=0.15, y=0.2)
    a.set(xlabel="L − C conditional gain (pp)", ylabel="Cube error reduction")
    forest(b, "rmse_mm", "e    Physical scale", "Δ conditional RMSE (mm)", 1)
    forest(c, "Z_rho", "f    Joint geometry", "Δ distance correlation", 1)
    save(f, "03_pairing")


def planning():
    f, ax = canvas(
        "04    Better readout leaves a large gap on lift goals",
        "Cube success over 12 seeds. Points show standard CEM, training retrieval alone and retrieval-initialized CEM. Bars span 95% crossed intervals.",
        h=8,
        rows=2,
        space=0.36,
    )
    d = read("planner_stats").query("metric=='success'")
    for a, g, t in zip(
        ax[0],
        ["all", "moved", "lift"],
        ["a    All 50 goals", "b    35 require motion", "c    18 require a lift"],
    ):
        title(a, t)
        for j, k in enumerate("ALCES"):
            for off, p, col in [(0.18, "P", teal), (0, "R", muted), (-0.18, "G", gold)]:
                r = d[(d.group == g) & (d.key == p + k)].iloc[0]
                a.plot(
                    100 * np.array([r.cross_lo, r.cross_hi]),
                    [4 - j + off] * 2,
                    c=col,
                    lw=1.3,
                )
                a.scatter(100 * r["mean"], 4 - j + off, c=col, s=21, zorder=3)
        a.set(
            yticks=range(5),
            yticklabels=[name[k] for k in "SECLA"],
            ylim=(-0.55, 4.55),
            xlabel="Success (%)",
            xlim=(-1, {"all": 68, "moved": 39, "lift": 18}[g]),
        )
    a, b, c = ax[1]
    title(a, "d    Late H1 vs SVReg")
    x = read("downstream_pairs").query("key=='PL-PA'")
    a.bar(
        np.arange(12), x.change * 35, color=[teal if v >= 0 else gold for v in x.change]
    )
    a.axhline(0, lw=0.8, c=ink)
    a.set(
        xticks=range(0, 12, 2),
        xticklabels=[str(i).zfill(2) for i in range(0, 12, 2)],
        xlabel="Seed suffix  ·  standard CEM",
        ylabel="Extra hits out of 35",
    )
    title(b, "e    Late H1 by goal direction")
    title(c, "f    Late H1 vertical error")
    df = read("planner").query("moved & arm=='L'")
    for j, (k, col) in enumerate([("PL", teal), ("RL", muted), ("GL", gold)]):
        v = df.query("key==@k").groupby("lift")[["success", "vertical_cm"]].mean()
        for axis, y in [(b, v.success * 100), (c, v.vertical_cm)]:
            axis.bar(np.arange(2) + 0.24 * (j - 1), y, width=0.21, color=col)
            axis.set(xticks=[0, 1], xticklabels=["Lower (17)", "Lift (18)"])
    b.set_ylabel("Success (%)")
    c.set_ylabel("Absolute error (cm)")
    f.legend(
        [Line2D([], [], marker="o", lw=1.7, c=col) for col in [teal, muted, gold]],
        ["Standard CEM", "Retrieval alone", "Retrieval + CEM"],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.65, 0.005),
    )
    save(f, "04_planning")


def failures():
    f, (a, b) = canvas(
        "S1    Which goals did each planner solve?",
        "Each cell counts successes across 12 seeds. Goals in each group are ordered by requested height change. The 15 near goals are excluded.",
        h=6.6,
        cols=2,
        space=0.31,
    )
    d = read("goal_results")
    f.subplots_adjust(left=0.122, wspace=0.42)
    for axis, g, t in [
        (a, "lower", "a    Target below start"),
        (b, "lift", "b    Lift required"),
    ]:
        z = d[d.group == g]
        order = z.groupby("task").dz_cm.first().sort_values().index
        axis.grid(False)
        title(axis, t)
        keys = [p + k for p in "PRG" for k in "ALCES"]
        mat = (
            z.pivot(index="key", columns="task", values="success")
            .loc[keys, order]
            .values
        )
        axis.imshow(
            mat,
            aspect="auto",
            cmap=LinearSegmentedColormap.from_list(
                "hits", ["#F2F5F8", "#71C2B0", "#03574E"]
            ),
            vmin=0,
            vmax=1,
        )
        for (i, j), v in np.ndenumerate(mat):
            if v:
                axis.text(
                    j,
                    i,
                    str(round(12 * v)),
                    ha="center",
                    va="center",
                    color=ink if v < 0.63 else "white",
                    fontsize=8,
                )
        for cut in [4.5, 9.5]:
            axis.axhline(cut, color="white", lw=3)
        axis.set(
            xticks=range(len(order)),
            xticklabels=order,
            yticks=range(len(keys)),
            yticklabels=[
                {"P": "CEM", "R": "Retrieve", "G": "Guided"}[k[0]] + "  " + name[k[1]]
                for k in keys
            ],
            xlabel="Goal index",
        )
        axis.tick_params(labelsize=8)
    save(f, "S1_goals")


if __name__ == "__main__":
    histories()
    theory()
    pairing()
    planning()
    failures()
