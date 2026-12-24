"""Generate all figures from the analysis tables, with no manual data points."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from .analyze import E, ROOT

INK = "#152F42"
GRAY = "#627788"
TEAL = "#00796F"
RED = "#B4492A"
BLUE = "#395D9F"
GOLD = "#B17C20"
COL = {"CPA": TEAL, "SV": GRAY, "H1": BLUE, "HistoryShuffle": GOLD, "MH": RED}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#BAC7D0",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.linewidth": 0.5,
        "grid.color": "#E0E6EA",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
    }
)


def table(name):
    return pd.read_csv(E / (name + ".csv"))


def save(fig, name, note):
    fig.text(0.015, 0.02, note, color=GRAY, fontsize=9)
    target = ROOT / "figures" / name
    for ext in ["png", "pdf"]:
        fig.savefig(
            target.with_suffix("." + ext), dpi=190, bbox_inches="tight", pad_inches=0.1
        )
    plt.close(fig)


def title(a, t):
    a.set_title(t, loc="left")


def panel(widths=(1, 1, 1), height=3.9):
    fig, axs = plt.subplots(
        1, len(widths), figsize=(12, height), gridspec_kw={"width_ratios": widths}
    )
    fig.subplots_adjust(left=0.074, right=0.975, top=0.85, bottom=0.226, wspace=0.38)
    return fig, axs


def phase():
    fig, ax = panel((1, 1, 1.2), 4.25)
    m = table("map").query("alpha==.2")
    cmap = LinearSegmentedColormap.from_list("saddle", [TEAL, "#F8F8F6", RED])
    for a, method, label in zip(
        ax, ["H1", "CPA"], ["a   Ordinary H1", "b   Conditional alignment"]
    ):
        z = m[m.method == method].pivot(index="beta", columns="q", values="kappa")
        a.grid(False)
        a.pcolormesh(
            z.columns,
            z.index,
            z,
            cmap=cmap,
            norm=TwoSlopeNorm(0, -0.36, 0.36),
            shading="nearest",
            rasterized=True,
        )
        a.contour(z.columns, z.index, z, levels=[0], colors=[INK], linewidths=1.35)
        a.scatter(
            0.95, 0.4, s=46, marker="o", edgecolor=INK, facecolor="white", zorder=4
        )
        a.set(
            xlabel="Object persistence  q",
            ylabel="Arm action coefficient  β",
            xticks=[0.91, 0.95, 0.99],
        )
        title(a, label)
    a = ax[2]
    g = table("empirical").groupby("history")
    x = g.population.mean().index
    a.axhline(0, c=INK, lw=1)
    a.errorbar(
        x,
        g.curvature.mean(),
        yerr=g.curvature.std(),
        fmt="o",
        ms=4,
        color=TEAL,
        capsize=2,
    )
    a.plot(x, g.population.mean(), lw=1.45, color=INK)
    a.text(6, 0.103, "Population", color=INK)
    a.text(6, 0.088, "Sample mean ± 1 SD", color=TEAL)
    a.set(
        xlabel="Past commands  H", ylabel="Angular curvature", xticks=[0, 4, 8, 12, 16]
    )
    title(a, "c   Marked point across histories")
    save(
        fig,
        "stability",
        "p = .90  ·  α = .20  ·  ridge = .10  ·  H = 10 in b  ·  teal: negative curvature, rust: positive  ·  c: 40 draws of 4,096 transitions each  ·  CPU FP64",
    )


def lines(a, g, x, y, c, name):
    series = g.groupby(x)[y]
    mean, sd = series.mean(), series.std()
    t = mean.index.to_numpy()
    a.fill_between(t, mean - sd, mean + sd, color=c, alpha=0.115, lw=0)
    a.plot(t, mean, color=c, marker="o", markersize=4, lw=1.8)
    a.text(
        t[-1] + 0.04 * (t[-1] - t[0]),
        mean.iloc[-1],
        name,
        color=c,
        va="center",
        fontsize=9,
        weight="bold",
    )


def capacity():
    fig, ax = panel((1.05, 1.12, 1), 4.2)
    v = table("confirm/scarce")
    a = ax[0]
    a.axhline(0.7, color=GRAY, ls="--", lw=0.9)
    for metric, col, name in [("obj", TEAL, "Object"), ("arm", RED, "Arm")]:
        lines(a, v[v.method == "CPA"], "step", metric, col, name)
    a.set(
        xlabel="Update",
        ylabel="Held-out R²",
        xlim=(-20, 790),
        xticks=[0, 150, 300, 600],
        ylim=(-0.18, 1.1),
    )
    title(a, "a   How CPA reallocates capacity")
    a = ax[1]
    a.fill_between([0.7, 1.01], [0.7, 0.7], [1.01, 1.01], color="#E3F2ED")
    a.axhline(0.7, c=GRAY, ls="--", lw=0.9)
    a.axvline(0.7, c=GRAY, ls="--", lw=0.9)
    r = v.query("step==600").pivot(
        index="seed", columns="method", values=["arm", "obj"]
    )
    for _, row in r.iterrows():
        a.plot(
            [row.arm.H1, row.arm.CPA],
            [row.obj.H1, row.obj.CPA],
            color="#B8C4C8",
            lw=0.75,
        )
    for method in ("H1", "CPA"):
        a.scatter(
            r.arm[method],
            r.obj[method],
            s=24,
            c=COL[method],
            zorder=4,
            edgecolor="white",
            lw=0.45,
        )
    a.text(0.33, 0.72, "CPA", color=TEAL, weight="bold")
    a.text(0.8, 0.21, "H1", color=BLUE, weight="bold")
    a.text(0.73, 0.85, "Both ≥ .70", color=TEAL, fontsize=9)
    a.set(
        xlabel="Arm R²",
        ylabel="Object R²",
        xlim=(0.28, 1.045),
        ylim=(min(-0.1, r.obj.H1.min() - 0.05), 1.1),
    )
    title(a, "b   Same seed, different objective")
    a = ax[2]
    dose = table("dose").query("step==600")
    for metric, col, name in [("obj", TEAL, "Object"), ("arm", RED, "Arm")]:
        lines(a, dose, "fraction", metric, col, name)
    a.axhline(0.7, color=GRAY, ls="--", lw=0.9)
    a.set(
        xlabel="Projected fraction removed",
        ylabel="Held-out R²",
        xlim=(-0.04, 1.34),
        xticks=[0, 0.25, 0.5, 0.75, 1],
    )
    title(a, "c   Separate dose experiment")
    save(
        fig,
        "capacity",
        "Three coordinates  ·  5% contact target  ·  α = .10  ·  10 past commands  ·  a–b: 20 paired seeds  ·  c: 20 fresh seeds  ·  bands ± 1 SD  ·  CPU replay",
    )


def effects():
    f, axes = panel((1, 1), 4.75)
    df = table("contact_effects")
    names = [
        "scalar",
        "limited",
        "scarce",
        "joint",
        "easy",
        "rare",
        "medium",
        "frequent",
        "short",
        "background",
        "object",
        "standard",
    ]
    titles = [
        "1 coordinate",
        "2 coordinates",
        "3 coordinates",
        "4 coordinates",
        "6, standard",
        "1% contact",
        "10% contact",
        "20% contact",
        "Object AR .95",
        "Distractor AR .99",
        "Object bias",
        "Standard init.",
    ]
    f.subplots_adjust(left=0.155, bottom=0.175, wspace=0.54)
    for a, metric, name in zip(
        axes, ["obj", "arm"], ["a   Object readout", "b   Arm readout"]
    ):
        d = (
            df[(df.control == "H1") & (df.metric == metric)]
            .set_index("case")
            .loc[names]
        )
        a.axvline(0, color=INK, lw=1)
        for j, row in enumerate(d.itertuples()):
            c = TEAL if row.lo > 0 else RED if row.hi < 0 else GRAY
            a.plot([row.lo, row.hi], [j, j], color=c, lw=1.4)
            a.scatter(row.delta, j, c=c, s=21, zorder=3)
        a.set(
            yticks=range(len(titles)),
            yticklabels=titles,
            xlabel="CPA minus H1   ·   ΔR²",
            xlim=(-1.1, 1.1),
        )
        a.invert_yaxis()
        title(a, name)
    save(
        f,
        "boundaries",
        "20 seeds per condition  ·  600 updates  ·  95% paired bootstrap intervals  ·  unspecified settings use four coordinates, arm bias and 5% contact  ·  CPU",
    )


def visual():
    f, axes = panel((1, 1, 1, 1), 4.2)
    f.subplots_adjust(left=0.107, right=0.98, wspace=0.29)
    v = table("visual_scores")
    names = ["SV", "H1", "CPA", "HistoryShuffle", "PairShuffle", "Slow", "Time", "Both"]
    labels = [
        "SVReg",
        "H1",
        "CPA",
        "Shuf. history",
        "Shuf. future",
        "Slow",
        "Time",
        "Both",
    ]
    for j, (a, task, stage) in enumerate(
        zip(axes, ["cube", "cube", "pusht", "pusht"], ["projected", "rollout"] * 2)
    ):
        for i, name in enumerate(names):
            vals = v[(v.method == name) & (v.task == task)][stage + "_obj"]
            c = COL.get(name, GRAY)
            a.scatter(vals, [i - 0.1, i, i + 0.1], s=22, color=c, alpha=0.38, lw=0)
            a.plot(vals.mean(), i, "D", color=c, ms=4.5)
        if stage == "rollout":
            a.axvline(0, lw=1, c=INK)
        a.set(
            yticks=range(8), yticklabels=labels if not j else [], xlabel="Endpoint R²"
        )
        a.invert_yaxis()
        title(
            a,
            [
                "a   Cube · observed",
                "b   Cube · predicted",
                "c   PushT · observed",
                "d   PushT · predicted",
            ][j],
        )
    save(
        f,
        "visual",
        "3 frozen SVReg encoders per environment  ·  diamonds: means  ·  dots: parents  ·  256 validation clips  ·  Cube height / PushT block XY  ·  5 steps  ·  L20Y",
    )


def decision():
    f, ax = panel((1.1, 1.12, 1.15), 4.5)
    f.subplots_adjust(left=0.103, right=0.98, wspace=0.52)
    d = table("trials")
    methods = ["SV", "H1", "CPA", "HistoryShuffle", "PairShuffle", "Slow"]
    labels = ["SVReg", "H1", "CPA", "Shuf. history", "Shuf. future", "Slow"]
    for a, side, head in zip(
        ax[:2], ["lift", "lower"], ["a   Lifts", "b   Lower targets"]
    ):
        for j, method in enumerate(methods):
            g = (
                d[(d.direction == side) & (d.method == method)]
                .groupby(["mode", "seed"])
                .hit.mean()
                .unstack()
            )
            for offset, mode, c in [(-0.14, "base", BLUE), (0.14, "matched", TEAL)]:
                y = j + offset
                a.scatter(g.loc[mode], np.full(3, y), s=22, color=c, alpha=0.34, lw=0)
                a.scatter(g.loc[mode].mean(), y, s=34, marker="D", color=c, lw=0)
        a.set(
            yticks=range(6),
            yticklabels=labels,
            xlim=(-0.035, 0.86),
            xticks=[0, 0.2, 0.4, 0.6, 0.8],
            xlabel="First hit within 4 cm",
        )
        a.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        a.invert_yaxis()
        title(a, head)
    a = ax[2]
    a.axvline(0, c=INK, lw=0.9)
    e = table("control_effects").query("metric=='balanced'")
    for i, ref in enumerate(methods[:2] + methods[3:]):
        for off, mode, col in [(-0.12, "base", BLUE), (0.12, "matched", TEAL)]:
            row = e[(e.control == ref) & (e["mode"] == mode)].iloc[0]
            a.plot([row.lo, row.hi], [i + off] * 2, lw=1.6, color=col)
            a.scatter(row.delta, i + off, s=24, c=col)
    a.set(
        yticks=range(5),
        yticklabels=labels[:2] + labels[3:],
        xlabel="Balanced gain, percentage points",
    )
    a.invert_yaxis()
    title(a, "c   CPA minus each control")
    f.text(0.10, 0.088, "●   Standard CEM", color=BLUE, weight="bold")
    f.text(0.28, 0.088, "●   Routed CEM", color=TEAL, weight="bold")
    f.text(
        0.47,
        0.088,
        "Dots: individual seeds     Diamonds: mean     Lines: 95% crossed bootstrap",
        fontsize=9,
    )
    save(
        f,
        "control",
        "Cube validation  ·  16 goals per direction × 3 frozen parents  ·  160 candidates × 8 rounds  ·  25 commands planned, 5 executed  ·  50-command limit  ·  L20Y",
    )


def probes():
    fig, ax = panel((1.15, 1, 1), 4.25)
    fig.subplots_adjust(left=0.075, right=0.98, wspace=0.45)
    a = ax[0]
    # Side-by-side endpoint distributions, one point per eligible donor.
    r = table("donors")
    for j, m in enumerate(["SV", "H1", "CPA", "HistoryShuffle"]):
        vals = r.query("method==@m").obj.to_numpy()
        a.scatter(
            j + np.random.default_rng(819).uniform(-0.2, 0.2, len(vals)),
            vals,
            s=11,
            color=COL[m],
            alpha=0.42,
            linewidths=0,
        )
        a.plot([j - 0.28, j + 0.28], [vals.mean()] * 2, c=INK, lw=1.7)
    a.axhline(0.70, c=GRAY, ls="--", lw=1)
    a.set(
        xticks=range(4),
        xticklabels=["SVReg", "H1", "CPA", "Shuf."],
        ylabel="Test object R²",
        xlabel="Continuation",
    )
    title(a, "a   Matched restarts")
    data = table("motion")
    for a, task, groups, head in zip(
        ax[1:],
        ["cube", "pusht"],
        [["cube", "arm"], ["block", "agent"]],
        ["b   Cube", "c   PushT"],
    ):
        d = (
            data.query("task==@task")
            .groupby(["factor", "method", "seed"])
            .error.mean()
            .unstack()
        )
        for j, m in enumerate(["SV", "H1", "CPA", "HistoryShuffle"]):
            for i, key in enumerate(groups):
                vals = d.loc[(key, m)].to_numpy()
                x = i * 5 + j
                a.scatter(
                    [x - 0.12, x, x + 0.12], vals, c=COL[m], s=19, alpha=0.47, lw=0
                )
                a.plot([x - 0.35, x + 0.35], [vals.mean()] * 2, c=COL[m], lw=2)
        a.axhline(1.0, ls="--", lw=0.9, c=GRAY)
        a.set(
            xticks=[1.5, 6.5],
            xticklabels=[key.title() for key in groups],
            ylim=(0, 1.13),
            ylabel="Normalized displacement error",
            xlabel="Body moved independently",
        )
        title(a, head)
    save(
        fig,
        "checks",
        "a: 68 selected donors, 600 updates  ·  b–c: SVReg, H1, CPA, shuffled history (left to right), 3 parents × 24 paths  ·  1 = no motion predicted  ·  L20Y",
    )


def pairing():
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    bank = table("ranking").pivot(
        index="seed", columns=["method", "task"], values="predicted"
    )
    diff = (bank.CPA - bank.H1).to_numpy()
    live = (
        table("trials")
        .query("direction=='lift' and mode=='matched'")
        .pivot(index="seed", columns=["method", "goal"], values="hit")
    )
    fig = plt.figure(figsize=(12, 6.55))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.15, 1, 1],
        left=0.077,
        right=0.98,
        top=0.93,
        bottom=0.17,
        wspace=0.21,
        hspace=0.78,
    )

    def grid(a, n):
        a.grid(False)
        a.set(
            yticks=range(3),
            yticklabels=bank.index,
            xticks=range(n),
            xticklabels=range(1, n + 1),
        )
        a.tick_params(axis="both", which="both", length=0, pad=5)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_xticks(np.arange(0.5, n - 0.5), minor=True)
        a.set_yticks([0.5, 1.5], minor=True)
        a.grid(visible=True, which="minor", color="white", linewidth=1.4)
        a.set_axisbelow(False)

    a = fig.add_subplot(gs[0, :])
    selected = table("ranking").pivot(
        index="seed", columns=["method", "task"], values="predicted_choice"
    )
    assert np.array_equal(
        diff > 0, (selected.CPA != selected.H1).to_numpy()
    ), "Revisit the bank color key if any new choice ties or improves"
    a.imshow(
        diff > 0, aspect="auto", cmap=ListedColormap(["#EDF1F4", RED]), vmin=0, vmax=1
    )
    grid(a, 24)
    a.set_xticklabels([f"{x+1}" for x in range(12)] * 2)
    for i, j in zip(*np.nonzero(diff)):
        a.text(
            j,
            i,
            f"{diff[i,j]:.2f}",
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=9,
        )
    a.axvline(11.5, lw=1.5, color=INK)
    title(
        a,
        "a   Predicted candidate choice  ·  CPA minus H1 regret (cm)  ·  lifts on left, lower targets on right",
    )
    palette = ["#EDF1F4", TEAL, RED, INK]
    for n, (ref, label) in enumerate(
        [
            ("H1", "b   H1"),
            ("HistoryShuffle", "c   Shuffled history"),
            ("PairShuffle", "d   Shuffled future"),
            ("SV", "e   SVReg"),
        ]
    ):
        a = fig.add_subplot(gs[1 + n // 2, n % 2])
        code = (live.CPA + 2 * live[ref]).to_numpy()
        a.imshow(code, aspect="auto", cmap=ListedColormap(palette), vmin=0, vmax=3)
        grid(a, 16)
        title(
            a,
            f"{label}   ·   {np.sum(code==1)} CPA only, {np.sum(code==2)} reference only",
        )
    fig.legend(
        handles=[
            Patch(fc=c, label=label)
            for c, label in zip(
                palette, ["Neither hit", "CPA only", "Reference only", "Both hit"]
            )
        ],
        bbox_to_anchor=(0.5, 0.055),
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    save(
        fig,
        "pairing",
        "a: gray = same choice, red = higher regret   ·   b–e: routed CEM on 16 distinct lift goals, fixed order   ·   rows are the three parent seeds   ·   L20Y",
    )


if __name__ == "__main__":
    phase()
    capacity()
    effects()
    visual()
    decision()
    probes()
    pairing()
