"""Build a vector review and overview from per-fit tables and archived scores."""

import matplotlib

matplotlib.use("Agg")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, sys
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path

H = Path("docs/mh_peira/conditional/repair")
O = Path(sys.argv[1]) / "out"


def data(name):
    return pd.read_csv(H / (name + ".csv"))


v = data("fits")
b = data("paired_deltas")
ink = "#153049"
teal = "#007b79"
red = "#bc4527"
blue = "#366699"
grey = "#738494"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#b6c4ce",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "xtick.color": ink,
        "ytick.color": ink,
        "pdf.fonttype": 42,
    }
)
pdf = PdfPages(H / "review.pdf")


def page(title, sub, n=2):
    global fig
    fig, axes = plt.subplots(1, n, figsize=(12, 5.75))
    fig.subplots_adjust(left=0.13, right=0.966, top=0.745, bottom=0.215, wspace=0.36)
    fig.text(0.05, 0.89, title, fontsize=19, weight="bold")
    fig.text(0.05, 0.82, sub, fontsize=11, color=grey)
    return axes


def end(
    label,
    foot="PushT development   /   256 native and 256 paired roots   /   3 fits   /   frozen encoder   /   2 × L20Y",
    preview=False,
):
    fig.text(0.05, 0.077, label, fontsize=10, weight="bold")
    fig.text(0.05, 0.032, foot, color=grey, fontsize=9)
    if preview:
        fig.savefig(H / "overview.png", dpi=145)
    pdf.savefig(fig)
    plt.close(fig)


def shade(ax, x, z, color, label):
    y = np.asarray(z)
    m = y.mean(0)
    e = y.std(0, ddof=1)
    ax.plot(x, m, "o-", color=color, label=label, ms=4)
    ax.fill_between(x, m - e, m + e, color=color, alpha=0.16, lw=0)


def grid(ax):
    ax.grid(axis="y", alpha=0.16)
    ax.set_axisbelow(True)


keys = [
    "release",
    "swap",
    "ordinary",
    "center",
    "rank",
    "distill",
    "unpaired",
    "paired",
    "paired_cap",
    "paired_off",
]
labs = [
    "Release",
    "Contrast swap",
    "Ordinary residual",
    "Centered MSE",
    "Direct ranking",
    "Distillation",
    "Unpaired",
    "Paired CPA",
    "Capped †",
    "No hinge †",
]
for i, ax in enumerate(
    page(
        "Does the learned correction improve decisions?",
        "Change in success versus the ordinary reader. Bars span the descriptive 95% paired bootstrap interval.",
    )
):
    dom = ["native", "paired"][i]
    z = b[(b.domain == dom) & (b.control == "reader")].set_index("method").loc[keys]
    ax.axvline(0, color=grey, lw=1)
    for j, (_, r) in enumerate(z.iterrows()):
        c = red if j == 7 else teal if j in [3, 8, 9] else blue
        ax.plot([r.lo, r.hi], [j, j], color=c, lw=2)
        ax.scatter(r.delta_pp, j, color=c, s=29)
    ax.set_yticks(range(len(keys)), labs if not i else [""] * len(keys))
    ax.invert_yaxis()
    ax.set_xlabel("Success difference (percentage points)")
    ax.set_title(["Native   /   reader 86.46%", "Matched poses   /   reader 39.06%"][i])
    ax.grid(axis="x", alpha=0.15)
end(
    "† Post hoc diagnostics. Intervals resample shared roots and fits. Reused scenes limit interpretation.",
    preview=True,
)
axes = page(
    "Where did the earlier objective lose ground?",
    "Ordinary versus 0.1 mean weight. Each substitution independently replaces the mean, contrasts or reader.",
)
err = data("errors")
for i, domain in enumerate(["native", "paired"]):
    ax = axes[i]
    z = data("swaps")
    z = z[(z.domain == domain) & (z.cell.str.len() == 4)]
    for j, color in enumerate([teal, blue]):
        t = (
            z[z.balanced == j].pivot(index="seed", columns="cell", values="success")
            * 100
        )
        ax.errorbar(
            np.arange(8) + 0.09 * (2 * j - 1),
            t.mean(),
            yerr=t.std(),
            fmt="o",
            color=color,
            capsize=3,
            label=["Original", "Equal domain"][j],
        )
    ax.set_xticks(range(8), [f"{i:03b}" for i in range(8)])
    ax.axhline([86.46, 39.06][i], color=grey, ls="--", lw=1)
    ax.set_xlabel("Mean  /  contrast  /  reader     (1 = replaced)")
    ax.set_ylabel("Success (%)")
    ax.set_title(domain.title())
    grid(ax)
    ax.legend(frameon=False, loc="lower left", fontsize=8, ncol=2)
    ax.margins(y=0.25)
end(
    "Dots and bars show the mean ± one fit SD. Dashed lines mark the original ordinary reader."
)
axes = page(
    "Changing the mean is expensive",
    "Endpoint MSE separates into common error and centered error. Lines connect matched fits under each sampler.",
)
for ax, k in zip(axes, ["context", "effect"]):
    for i, domain in enumerate(["native", "paired"]):
        for j in [0, 1]:
            t = err[(err.domain == domain) & (err.balanced == j)].pivot(
                index="seed", columns="weight", values=k
            )
            x = 2 * i + j
            for _, row in t.iterrows():
                ax.plot(
                    [x - 0.18, x + 0.18],
                    [row.loc[1.0], row.loc[0.1]],
                    "o-",
                    color=[teal, blue][i],
                    ms=4,
                    lw=1.5,
                    alpha=0.75,
                )
    ax.set_xticks(range(4), ["Native", "Native*", "Paired", "Paired*"])
    ax.set_title({"context": "Menu mean", "effect": "Action differences"}[k])
    ax.set_ylabel("Mean squared error per coordinate")
    grid(ax)
end(
    "Left dot = ordinary MSE. Right dot = reduced mean weight. Asterisk marks equal-domain sampling."
)
axes = page(
    "Feasible corrections seldom transfer with a guarantee",
    "Left uses training outcomes. Right uses the locked validation predictions and an after-the-fact teacher.",
)
d = data("margins")
for i, domain in enumerate(["native", "paired"]):
    t = d[(d.domain == domain) & (d.limit == 1024)].pivot(
        index="seed", columns="threshold", values="coverage"
    )
    shade(axes[0], t.columns.to_numpy(), 100 * t, [teal, blue][i], domain)
axes[0].set(
    xlabel="Required verified score gap",
    ylabel="Rescuable failures covered (%)",
    xscale="log",
    title="Coverage of measured corrections",
)
axes[0].legend(frameon=False)
grid(axes[0])
for j, (key, color) in enumerate(
    [("paired", red), ("center", teal), ("paired_off", blue)]
):
    ys = []
    for i in range(3):
        a = np.load(O / f"assessment{i}.npz")
        s = np.load(
            O
            / (
                (f"correct{i}_" if not j else f"result{i}_" if j == 1 else f"extra{i}_")
                + key
                + ".npz"
            )
        )["s"]
        m = a["valid"] & (np.arange(768) >= 256)
        r = abs(s - a["s"]).max(1)[m] * 2 / a["m"][m]
        x = np.geomspace(0.01, 200, 90)
        ys.append((r[:, None] < x).mean(0) * 100)
    shade(
        axes[1], x, np.array(ys), color, ["Paired CPA", "Centered MSE", "No hinge"][j]
    )
axes[1].axvline(1, color=grey, ls="--")
axes[1].set(
    xlabel="Error divided by half the margin",
    ylabel="Verified mixed rows below threshold (%)",
    xscale="log",
    title="Matched poses  /  transfer",
)
axes[1].legend(frameon=False, fontsize=9)
grid(axes[1])
end(
    "A ratio below one certifies a winning choice. Shading gives ± one fit SD.",
    "PushT   /   1,024 training roots and 256 validation roots per domain   /   3 fits   /   2 × L20Y",
)
axes = page(
    "Continuation losses outweigh immediate rescues",
    "Changes versus the ordinary reader. A late hit occurs during the fixed continuation after the first 25 steps.",
)
for ax, domain in zip(axes, ["native", "paired"]):
    keys = ["center", "unpaired", "paired", "paired_off"]
    z = v[v.domain == domain].groupby("method").sum(numeric_only=True).loc[keys]
    x = np.arange(4)
    for sign, tag, early, c in [
        (1, "rescues", "early_rescue", teal),
        (-1, "harms", "early_lost", red),
    ]:
        ax.bar(x, sign * z[early], color=c, width=0.6)
        ax.bar(
            x,
            sign * (z[tag] - z[early]),
            bottom=sign * z[early],
            color=c,
            alpha=0.46,
            width=0.6,
        )
        for i, a in enumerate(z[tag]):
            ax.text(
                i,
                sign * (a + 1),
                f"{sign*a:+d}",
                ha="center",
                va="bottom" if sign > 0 else "top",
                fontsize=9,
            )
    ax.axhline(0, color=ink, lw=1)
    ax.set_xticks(x, ["Centered", "Unpaired", "Paired", "No hinge"])
    ax.set_title(domain.title())
    ax.set_ylabel("Rescues (+) and harms (−), slots")
    ax.margins(y=0.24)
    grid(ax)
end(
    "Solid marks early hits. Light marks continuation hits. Counts pool 3 fits on the same roots."
)
axes = page(
    "What changed after the implementation fix?",
    "Ranking gradients are now zero on all-win and all-failure menus. Historical runs used a finite sentinel.",
)
t = data("replay")
for k, c, name in [
    ("paired", red, "Original bug"),
    ("correct_paired", teal, "Corrected"),
]:
    z = t[t.method == k]
    for ax, field in zip(axes, ["mse", "hinge"]):
        a = z.pivot(index="seed", columns="step", values=field)
        shade(ax, a.columns.to_numpy(), a, c, name)
for ax, label in zip(axes, ["Training endpoint MSE", "Weighted hinge gradient norm"]):
    ax.set_ylabel(label)
    ax.set_xlabel("Optimizer step")
    ax.legend(frameon=False)
    grid(ax)
end(
    "Mini-batch snapshots every 16 steps. Shaded area shows ± one fit SD. Norms precede clipping.",
    "PushT   /   matched seeds 3072–3074   /   frozen transition and reader   /   AdamW   /   2 × L20Y",
)
axes = page(
    "The same eight commands can rescue or lose a win",
    "First paired examples in fit 3072. Color shows the decision score. Rings mark choices and stars mark successful commands.",
)
e = data("examples")
for ax, case in zip(axes, ["rescue", "harm"]):
    z = e[(e.domain == "paired") & (e.case == case)]
    mat = (
        z.pivot(index="method", columns="action", values="score")
        .loc[["reader", "teacher", "paired", "center", "paired_off"]]
        .values
    )
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.scatter(
        mat.argmax(1), np.arange(5), s=680, facecolors="none", edgecolors=red, lw=2
    )
    for (i, j), a in np.ndenumerate(mat):
        ax.text(
            j,
            i,
            f"{a:.2f}",
            color="white" if a > 0.58 else ink,
            ha="center",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(range(5), ["Reader", "Teacher", "Paired", "Centered", "No hinge"])
    ax.set_xticks(
        range(8), [str(i) + ("*" if a else "") for i, a in enumerate(z.win.values[:8])]
    )
    ax.set_title(f"{case.title()}    /    row {z.slot.iloc[0]}")
    ax.set_xlabel("Command ID")
end(
    "Teacher scores use realized outcomes. Greedy selection uses unrounded scores.",
    "PushT   /   paired validation   /   2 illustrative examples   /   frozen reader   /   2 × L20Y",
)
axes = page(
    "Information access determines controlled recovery",
    "With five actions, the object response is removed by construction. Identical observations can require opposite choices.",
    3,
)
syn = data("synthetic")
ph = ["acquired", "removed", "hidden", "distractor", "history"]
for ax, field, label in zip(
    axes,
    ["success", "interaction_mse", "spread"],
    ["Acceptable fraction", "Interaction MSE", "Score variance"],
):
    for env, c in [("first_hit", teal), ("common", blue)]:
        z = syn.query("k==5 and anchor==0 and env==@env").pivot(
            index="seed", columns="phase", values=field
        )[ph]
        shade(ax, np.arange(5), z, c, env.replace("_", " "))
    ax.set_xticks(range(5), ["Full", "Cut", "Hidden", "Cue", "History"], rotation=24)
    ax.set_title(label)
    grid(ax)
axes[0].legend(frameon=False, fontsize=8)
end(
    "Error bands give ± one seed SD. Cue correlation reverses. History restores the missing variable explicitly.",
    "Controlled linear response   /   20 seeds   /   128 evaluation pairs per seed   /   floating point 64   /   2 × L20Y",
)
axes = page(
    "Action assignment and compute",
    "The assignment test compares the same commands across both poses. Timing includes evaluation and varies with GPU contention.",
)
rv = data("reversals")
rt = data("runtime")
keys = ["reader", "center", "rank", "unpaired", "paired", "paired_cap", "paired_off"]
for i, k in enumerate(keys):
    zz = rv[rv.method == k].accuracy * 100
    axes[0].errorbar(
        zz.mean(),
        i,
        xerr=zz.std(),
        fmt="o",
        capsize=3,
        color=red if k == "paired" else teal,
    )
axes[0].set_yticks(
    range(7), ["Reader", "Centered", "Rank", "Unpaired", "Paired", "Capped", "No hinge"]
)
axes[0].set_xlabel("Reversal accuracy (%)")
axes[0].axvline(86.5, color=grey, ls="--")
axes[0].invert_yaxis()
for k, c in zip(
    ["rank", "unpaired", "paired", "paired_cap", "distill"],
    [grey, blue, red, teal, "#965d9d"],
):
    x = rt[rt.method == k].seconds
    y = v[(v.method == k) & (v.domain == "paired")].success * 100 - 39.0625
    axes[1].errorbar(
        x.mean(),
        y.mean(),
        xerr=x.std(),
        yerr=y.std(),
        fmt="o",
        label=k,
        color=c,
        capsize=3,
    )
axes[1].axhline(0, color=grey, ls="--")
axes[1].set_xlabel("Elapsed seconds per fit under parallel load")
axes[1].set_ylabel("Paired gain vs reader (pp)")
axes[1].legend(frameon=False, ncol=2, fontsize=8)
axes[1].margins(y=0.35)
grid(axes[1])
end(
    "Only 27 roots support strict reversals. Bars show ± one fit SD. Timings exclude cached features and teacher search."
)
pdf.close()
