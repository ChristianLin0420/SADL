"""Replot using the checked results only. Conditioned comparisons share episodes."""

from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

H = Path("docs/mh_peira/conditional/escape")
ink = "#182c43"
grey = "#51677e"
teal = "#00766d"
red = "#bc482a"
blue = "#435997"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": grey,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd1d8",
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)


def read(k):
    return pd.read_csv(H / f"{k}.csv")


pdf = PdfPages(H / "review.pdf")


def fig(i, title, intro):
    f = plt.figure(figsize=(11.7, 7.1))
    f.text(
        0.05,
        0.944,
        "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment",
        weight="bold",
        fontsize=10,
        color=teal,
    )
    f.text(0.925, 0.944, f"{i:02d}", weight="bold", fontsize=10, color=teal)
    f.text(0.05, 0.86, title, fontsize=19, weight="bold")
    f.text(0.05, 0.81, intro, color=grey, fontsize=10.5)
    return f


def save(f, name, body, foot):
    f.text(0.05, 0.125, body, fontsize=10.5, linespacing=1.5)
    f.text(0.05, 0.045, foot + "   ·   2 × L20Y", fontsize=8.5, color=grey)
    f.savefig(H / (name + ".png"), dpi=150)
    pdf.savefig(f)
    plt.close(f)


def axes(f):
    return [f.add_axes([l, 0.29, 0.30, 0.43]) for l in [0.161, 0.635]]


def points(ax, groups, labels, title, unit, ref=0, scale=100, focus=(0,), dec=2):
    ax.set_title(title, loc="left", pad=14, fontsize=12)
    ax.axvline(ref * scale, ls="--", lw=0.9, color=grey)
    for i, v in enumerate(groups):
        x = np.array(v) * scale
        c = teal if i in focus else grey
        ax.scatter(x, i + np.linspace(-0.11, 0.11, len(x)), s=21, color=c, alpha=0.55)
        ax.scatter(x.mean(), i, s=42, color=c, marker="D")
        ax.text(
            1.02,
            i,
            f"{x.mean():.{dec}f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=c,
            fontfamily="monospace",
            weight="bold",
            fontsize=9,
        )
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.set_xlabel(unit)
    ax.grid(axis="x", alpha=0.17)


dots = "Three fits shown as dots, diamonds show means"
d = read("test_scores")


def vals(m, q, a):
    return d[(d.menu == m) & (d.domain == q) & (d.method == a)].success.values


families = ["transform", "actors"]
names = ["Plan transforms", "Learned actors"]
f = fig(
    1,
    "The frozen reader already captures the native gain",
    "PushT on 1,024 new episodes. Every scorer uses the same eight plans per start within its panel.",
)
for ax, m, title in zip(axes(f), families, names):
    points(
        ax,
        [
            vals(m, "native", k)
            for k in ["cpa", "base", "best", "mse", "visible", "release", "oracle"]
        ],
        ["CPA", "Before update", "Control", "MSE", "Pixel access", "Release", "Oracle"],
        title,
        "Native success (%)",
        vals(m, "native", "release").mean(),
    )
save(
    f,
    "native",
    "The learned actors made a better menu on average. CPA rescued 60 wins and lost 31 against release across the three fits.\nThe same reader before the update achieved seven more successes. The transform menu lost 232 wins net with CPA.",
    dots
    + "  ·  dashed release  ·  control selected on validation  ·  first 25 actions then 25 with the reference",
)
f = fig(
    2,
    "Better than release did not mean better than the reader",
    "Paired bootstrap differences in success. Positive values favor the proposed update. Uncertainty is descriptive.",
)
v = read("intervals")
for ax, m, title in zip(axes(f), families, names):
    ax.set_title(title, loc="left", pad=14)
    sel = v[(v.menu == m) & (v.group == "all")]
    lab = []
    for i, (dom, vs) in enumerate(
        [(d0, x) for d0 in ["native", "paired"] for x in ["release", "best", "base"]]
    ):
        r = sel[(sel.domain == dom) & (sel.vs == vs)].iloc[0]
        col = teal if dom == "native" else blue
        lab.append(
            ("Native" if dom == "native" else "Paired")
            + " / "
            + {"best": "control", "release": "release", "base": "reader"}[vs]
        )
        ax.plot([r.lo * 100, r.hi * 100], [i, i], color=col)
        ax.scatter([r.delta * 100], [i], color=col, s=33)
        ax.text(
            1.02,
            i,
            f"{r.delta*100:+.2f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=col,
            fontfamily="monospace",
        )
    ax.axvline(0, color=grey, ls="--", lw=1)
    ax.set(
        yticks=range(6),
        yticklabels=lab,
        ylim=(5.5, -0.5),
        xlabel="CPA difference (percentage points)",
    )
    ax.grid(axis="x", alpha=0.13)
save(
    f,
    "contrasts",
    "Both paired comparisons against release were positive. Neither survived comparison with the same reader before adaptation.\nThe two menus have only ten and six pairs requiring different winning indices. Conflict estimates are too imprecise for adoption.",
    "10,000 crossed draws  ·  3 fits  ·  1,024 native starts and 512 paired roots  ·  95% percentile intervals  ·  common 3072 teacher",
)
f = fig(
    3,
    "A positive training direction did not certify transfer",
    "Each panel shows mean directional derivatives on training and independent certification roots, in thousandths of return.",
)
g = read("directions")
c = read("cert_derivatives")
for ax, m, title in zip(axes(f), families, names):
    arr = []
    lab = []
    for k, cap in zip(
        ["native", "paired", "contrast"], ["Native", "Paired", "Visual swap"]
    ):
        arr.extend(
            [
                g[g.menu == m]["swap" if k == "contrast" else k],
                c[(c.menu == m) & (c.objective == k)].derivative,
            ]
        )
        lab.extend([cap + " / fit", cap + " / new"])
    points(
        ax,
        arr,
        lab,
        title,
        "Directional derivative × 1,000",
        scale=1000,
        focus=(1, 3, 5),
        dec=3,
    )
save(
    f,
    "certificate",
    "With the learned actors the paired slope reversed sign on all three fits. No simultaneous lower bound was positive.\nThe distribution-free penalties exceed the measured effects by orders of magnitude. A weak bound cannot prove impossibility.",
    dots
    + "  ·  512 training roots per domain  ·  768 native and 512 paired certification roots  ·  dashed zero",
)
f = fig(
    4,
    "The code changed decisions without improving success",
    "Each perturbation affects only the extra visual path. Physical actions, incumbent features and recorded outcomes stay fixed.",
)
p = read("probes")
for ax, m, title in zip(axes(f), families, names):
    q = p[p.menu == m]
    points(
        ax,
        [
            q[q.method == k].value
            for k in ["correct", "base", "swap", "common", "light"]
        ],
        ["CPA", "Before update", "Swapped", "Pair mean", "Brightness"],
        title,
        "Shifted success (%)",
        q[q.method == "base"].value.mean(),
    )
save(
    f,
    "attribution",
    "With learned actors, the visual update changed 17.58% of paired choices. Swapping the added input changed 14.36% versus\nCPA yet left mean success almost unchanged. Correct correspondence has no demonstrated advantage on these scenes.",
    dots
    + "  ·  512 shifted roots  ·  2 poses per root  ·  dashed frozen reader  ·  brightness changes the extra path only",
)
f = fig(
    5,
    "Controlled pressure erased an acquired object direction",
    "A rank-two linear predictor faces a change in the variance of the training stream. The evaluation distribution stays fixed.",
)
t = read("trajectory")
ax = f.add_axes([0.09, 0.29, 0.39, 0.43])
ax.axvspan(48, 128, color="#edf0f4")
for press, key, col, ls in [
    (0, "object", blue, "--"),
    (1, "arm", grey, ":"),
    (1, "object", teal, "-"),
]:
    z = t[(t.pressure == press) & (t.method == "ordinary")].groupby("step")[key]
    x = z.mean().index.to_numpy()
    y = z.mean().to_numpy()
    sd = z.std().to_numpy()
    ax.fill_between(x, y - sd, y + sd, color=col, alpha=0.15)
    ax.plot(x, y, color=col, ls=ls, lw=2)
ax.set(
    xticks=[0, 48, 88, 128, 160],
    xlabel="Moment updates",
    ylabel="Held-out linear probe R²",
)
ax.set_title("Object under pressure (green)", loc="left", pad=14)
ax.text(88, 0.55, "Variance shift", ha="center", color=grey)
ax = f.add_axes([0.655, 0.29, 0.245, 0.43])
u = t[(t.pressure == 1) & (t.step == 128)]
points(
    ax,
    [u[u.method == a].object for a in ["ordinary", "cpa", "ordinary_pg"]],
    ["At loss", "CPA", "Ordinary PG"],
    "Single update at step 128",
    "Object R²",
    scale=1,
    focus=(1,),
    dec=3,
)
save(
    f,
    "trajectory",
    "The dashed ordinary trajectory and dotted arm readout stay near one. At loss, CPA restored part of the object signal.\nOrdinary policy gradient did as well. Returning to the ordinary training stream alone restored almost the full signal.",
    "20 seeds  ·  line bands show ±1 sample SD  ·  right dots are individual seeds  ·  1,024 fit and 2,048 test observations  ·  synthetic",
)
f = fig(
    6,
    "The main synthetic gains were shared with a simpler update",
    "Mean paired return on ten controlled tasks. Each cell averages 20 seeds at two widths and two action counts. Higher is better.",
)
sy = read("synthetic")
a = (
    sy.groupby(["case", "method"])
    .paired.mean()
    .unstack()[["locked", "mse", "ordinary", "cpa", "shuffle", "bound_step"]]
)
sd = sy.groupby(["case", "method"]).paired.std().unstack()[a.columns]
ax = f.add_axes([0.155, 0.23, 0.77, 0.48])
ax.imshow(a, cmap="Blues", aspect="auto", vmin=0.23, vmax=0.99)
ax.set_xticks(
    range(6), ["Restricted", "Ridge", "Ordinary PG", "CPA", "Shuffled", "Bound step"]
)
ax.xaxis.tick_top()
ax.set_yticks(range(len(a)), a.index)
for i, row in enumerate(a.values):
    for j, x in enumerate(row):
        col = "white" if x > 0.63 else ink
        ax.text(
            j,
            i,
            f"{x:.3f} ±{sd.iloc[i,j]:.2f}",
            ha="center",
            va="center",
            color=col,
            fontsize=9,
            fontfamily="monospace",
        )
        if j == row.argmax():
            ax.plot(
                [j - 0.35, j + 0.35],
                [i + 0.33, i + 0.33],
                lw=1.8,
                color=teal if x < 0.63 else "white",
            )
save(
    f,
    "synthetic",
    "CPA recovered performance with multiple winners but degraded a shared optimum. With the object hidden, the signal vanished.\nThe bound-based step was usually too small to move the greedy choice. Historical input and visible object cases are matched.",
    "Mean ± SD across 80 configurations per cell  ·  256 paired evaluation roots per configuration  ·  best displayed mean underlined",
)
f = fig(
    7,
    "Performance changed with the visual backbone",
    "Earlier SVReg and early H1 + SVReg models score the same plans by predicted latent distance. Fixed update size of one.",
)
d1 = read("backbones")
for ax, domain, title in zip(
    axes(f), ["native", "paired"], ["Native starts", "Shifted poses"]
):
    arr = []
    lab = []
    for m in families:
        for b in ["A", "E"]:
            for key in ["cpa", "ordinary"]:
                v1 = d1[
                    (d1.menu == m)
                    & (d1.domain == domain)
                    & (d1.backbone == b)
                    & (d1.method == key)
                ]
                arr.append(v1.delta)
                lab.append(
                    ("Plans" if m == "transform" else "Actors")
                    + " / "
                    + ("SV" if b == "A" else "H1")
                    + " / "
                    + ("CPA" if key == "cpa" else "PG")
                )
    points(
        ax,
        arr,
        lab,
        title,
        "Change from frozen backbone (pp)",
        scale=100,
        focus=(0, 2, 4, 6),
    )
save(
    f,
    "backbones",
    "All methods retain the same 3072 proposals and continuation. This isolates how a fixed representation update behaves across\npreviously trained encoders. Head architecture and available actions differ from direct execution by a standalone model.",
    "3 archived checkpoint pairs  ·  1,024 native and 1,024 paired rows  ·  dots show seeds  ·  diamonds show means  ·  dashed zero",
)
f = fig(
    8,
    "Which switches changed success?",
    "Native test  ·  left panel compares CPA with release. The right panel isolates the effect of adding CPA to the same reader.",
)
ax = f.add_axes([0.105, 0.31, 0.33, 0.38])
cal = read("calibration").query("domain == 'native' and arm == 'cpa'")
ax.axhline(0, lw=1, color=grey, ls="--")
for m, color, name in [("transform", red, "Transforms"), ("actors", teal, "Actors")]:
    sub = cal[cal.menu == m].groupby("bin")["observed"].mean()
    ax.plot(sub.index, 100 * sub.values, color=color, label=name, marker="o")
ax.set(
    xticks=range(1, 6),
    xlabel="Score advantage over release, low to high fifth",
    ylabel="Success difference (pp)",
)
ax.set_title("Observed benefit by score margin", loc="left", pad=15)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.07))
ax = f.add_axes([0.63, 0.31, 0.31, 0.38])
ax.set_title("First rescue and first loss per menu", loc="left", pad=15)
rows = []
eps = read("native_index").iloc[-1024:]
with np.load(H / "decisions.npz") as data:
    for i, name in enumerate(["Transform", "Actor"]):
        prefix = f"{i}_native_"
        y = data[prefix + "labels"].astype(int)
        old = data[prefix + "base"]
        new = data[prefix + "cpa"]
        j = np.arange(len(y))
        change = y[j, new] - y[j, old]
        for sign in (1, -1):
            k, t = np.argwhere(change == sign)[0]
            rows.append(f"{name}  {'+' if sign==1 else '−'}\nEp. {eps.iloc[t].episode}")
            r = len(rows) - 1
            for col, hit in enumerate(y[t]):
                ax.scatter(
                    col,
                    r,
                    s=490,
                    marker="s",
                    color=teal if hit else "#f4d9d0",
                    edgecolor="none",
                )
                tag = "B" if old[k, t] == col else "C" if new[k, t] == col else ""
                ax.text(
                    col,
                    r,
                    tag,
                    ha="center",
                    va="center",
                    weight="bold",
                    color="white" if hit else ink,
                )
ax.set(
    yticks=range(4),
    yticklabels=rows,
    xticks=range(8),
    xlabel="Candidate index  ·  0 is release",
    ylim=(3.55, -0.55),
    xlim=(-0.5, 7.5),
)
ax.tick_params(length=0, pad=6)
save(
    f,
    "switches",
    "Green cells succeeded and peach cells failed. B marks the original reader and C the updated reader. Both actor examples switched\nfrom 3 to 2 with opposite results. Among 693 actor switches across fits, 7 helped, 14 hurt and 672 preserved the outcome.",
    "Earliest case per sign in fit and test row order  ·  bins within each fit and menu, including ties  ·  descriptive only",
)
pdf.close()
