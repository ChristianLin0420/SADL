"""Figures drawn from the saved decisions with the review archive as input."""

from .report import *
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ink = "#172c42"
grey = "#586e80"
red = "#b73927"
teal = "#00766e"
light = "#ccd8df"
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
        "axes.edgecolor": light,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)
pdf = PdfPages(H / "review.pdf")


def read(f):
    return pd.read_csv(H / (f + ".csv"))


def fig(i, title, intro):
    f = plt.figure(figsize=(11.7, 7.1))
    f.text(
        0.055,
        0.94,
        f"CPA    /    PUSHT      +      CONDITIONAL RETURNS                                   RESEARCH REVIEW      ·      {i:02d}",
        weight="bold",
        fontsize=10,
        color=teal,
    )
    f.text(0.055, 0.865, title, fontsize=20, weight="bold")
    f.text(0.055, 0.81, intro, color=grey, fontsize=11)
    return f


def save(f, name, body, foot):
    f.text(0.055, 0.125, body, fontsize=10.5, linespacing=1.5)
    f.text(0.055, 0.043, foot + "    ·    2 × L20Y", fontsize=8.5, color=grey)
    f.savefig(H / (name + ".png"), dpi=155)
    pdf.savefig(f)
    plt.close(f)


def dots(ax, groups, labels, title, unit, ref=None, scale=100, highlight=0):
    ax.set_title(title, loc="left", pad=14, fontsize=12)
    if ref is not None:
        ax.axvline(ref, ls="--", lw=1, color=grey)
    for i, v in enumerate(groups):
        x = np.asarray(v) * scale
        c = teal if i == highlight else grey
        ax.scatter(x, i + np.linspace(-0.09, 0.09, len(x)), s=24, color=c, alpha=0.55)
        ax.scatter(x.mean(), i, s=48, color=c, marker="D")
        ax.text(
            1.02,
            i,
            f"{x.mean():.2f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=c,
            fontfamily="monospace",
            weight="bold",
        )
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.set_xlabel(unit)
    ax.grid(axis="x", alpha=0.17)


def axes(f):
    return [f.add_axes([l, 0.295, 0.30, 0.435]) for l in [0.16, 0.625]]


d = read("scores")


def get(dom, a, k="raw"):
    return d.query("domain==@dom and method==@a and mode==@k").success.values


f = fig(
    1,
    "CPA preserved the release by making zero switches",
    "Single change allowed at the first plan. Each candidate runs for 25 actions and returns to the same controller for 25 more.",
)
l, r = axes(f)
dots(
    l,
    [
        get("native", a, k)
        for a, k in [
            ("cpa", "selected"),
            ("release", "raw"),
            ("setloss", "selected"),
            ("cpa", "raw"),
            ("direct_cpa", "raw"),
            ("oracle", "raw"),
        ]
    ],
    ["CPA selected", "Release", "Set selected", "CPA raw", "Distilled CPA", "Oracle"],
    "New native starts",
    "Success (%)",
    get("native", "release").mean() * 100,
)
dots(
    r,
    [get("paired", a) for a in ["cpa", "release", "mse", "rank", "frozen", "oracle"]],
    ["CPA", "Release", "MSE", "Rank", "Frozen CPA", "Oracle"],
    "Shifted pairs",
    "Success (%)",
    get("paired", "release").mean() * 100,
)
save(
    f,
    "downstream",
    "Unfiltered CPA rescued 63 failures and broke 171 wins on the new native panel. On shifted pairs it gained 1.63 points\nover release and trailed MSE by 2.08 points. The oracle uses measured outcomes and is unavailable to a controller.",
    "512 new episodes and 256 paired scenes  ·  3 fits shown as dots, diamonds show means  ·  dashed release  ·  matched replay",
)
f = fig(
    2,
    "The interaction constraint admits a blind scorer",
    "An additive scorer cancels out of the cross-state difference. Its training error of 0.509 already passes the 0.55 budget.",
)
l, r = axes(f)
me = read("mechanism")
names = ["cpa", "mse", "frozen", "common", "shuffle", "action"]
for ax, k, t, unit, v, scale in [
    (l, "B", "Interaction error", "Mean B, lower is better", 0.55, 1),
    (r, "reversal", "Ordering on reversals", "Correct assignment (%)", 50, 100),
]:
    dots(
        ax,
        [me[me.method == a][k] for a in names],
        ["CPA", "MSE", "Frozen CPA", "Mean only", "Shuffled", "Action only"],
        t,
        unit,
        v,
        scale,
    )
save(
    f,
    "interaction",
    "CPA had smaller worst-case interaction error than MSE, yet its ordering on strict reversals was near chance. A small\nscore amplitude can reduce error on tied outcomes. Neither the bound nor passing the budget certifies useful choices.",
    "256 shifted pairs  ·  27 roots with reversals, pooled action comparisons  ·  dots show 3 fits  ·  dashed budget and chance  ·  256 updates",
)
f = fig(
    3,
    "The largest predicted gains still lost more wins",
    "Predictions were sorted before grouping. Each group contains about 307 matched episode and checkpoint combinations.",
)
l = f.add_axes([0.106, 0.295, 0.36, 0.43])
r = f.add_axes([0.575, 0.295, 0.35, 0.43])
c = read("calibration").query('method=="cpa"')
for key, col, label in [
    ("predicted", teal, "Predicted"),
    ("realized", red, "Observed"),
]:
    l.plot(c.quintile, c[key] * 100, "o-", color=col, lw=2)
    l.annotate(
        label,
        (5, c[key].iloc[-1] * 100),
        xytext=(5, 0),
        textcoords="offset points",
        color=col,
        va="center",
    )
l.set(
    xlabel="Predicted advantage quintile",
    ylabel="Mean advantage × 100",
    xticks=range(1, 6),
    xlim=(0.7, 6.5),
)
l.axhline(0, color=grey, lw=0.9)
l.set_title("CPA raw choices", loc="left")
u = read("actions")
for j in range(8):
    y = u[u.action == j].rate.values * 100
    r.scatter([j] * len(y), y, color=grey, alpha=0.5)
    r.scatter(j, y.mean(), color=teal if j == 0 else ink, marker="D")
r.set(
    xticks=range(8),
    xticklabels=["Ref", "0.78", "1.22", "+ turn", "− turn", "+ bend", "− bend", "0.48"],
    ylabel="Success (%)",
    xlabel="Fixed plan transform",
)
r.tick_params(axis="x", rotation=30)
r.axhline(get("native", "release").mean() * 100, color=grey, ls="--", lw=1)
r.set_title("Fixed alternatives", loc="left")
save(
    f,
    "calibration",
    "In the highest quintile CPA gained 24 successes and lost 54. Every fixed transform was worse on average than the original\nplan. A useful controller has to identify exceptions reliably, even when successful alternatives exist.",
    "512 new native episodes  ·  left pooled descriptive counts  ·  right dots show 3 checkpoints, diamonds show means  ·  dashed release",
)
f = fig(
    4,
    "Only a few pairs require distinct successful choices",
    "The first shifted pair with disjoint winners illustrates a mismatch between testing an assignment and deploying a controller.",
)
i = int(np.where(masks(Q[0])["conflict"])[0][0])
rgb = np.load(W / "roots" / f"{99000+i}.npz")["rgb"]
for j, label in enumerate(["Initial state 0", "Initial state 1", "Shared goal"]):
    ax = f.add_axes([0.085 + 0.29 * j, 0.47, 0.24, 0.265])
    ax.imshow(rgb[j])
    ax.axis("off")
    ax.set_title(label, fontsize=10)
ax = f.add_axes([0.14, 0.286, 0.74, 0.128])
ax.imshow(Q[0, i], aspect="auto", cmap=mpl.colors.ListedColormap(["#e4ebef", teal]))
ax.set_yticks([0, 1], ["State 0", "State 1"])
ax.set_xticks(np.arange(16))
ax.axvline(7.5, color="white", lw=4)
for row in range(2):
    for j in range(16):
        ax.text(
            j,
            row,
            "Hit" if Q[0, i, row, j] else "·",
            color="white" if Q[0, i, row, j] else grey,
            va="center",
            ha="center",
        )
ax.set_xlabel(
    "Action index     /     State 0 offers 0–7 and state 1 offers 8–15 at deployment"
)
save(
    f,
    "scene",
    "State 0 only wins with action 9, which is absent from its own proposals. Across 256 pairs, 11 have disjoint winning\nsets. Eight remain solvable on both sides at deployment. Only five of those require different transform indices.",
    "Root 99007  ·  exact hits within 50 steps  ·  same 16 actions crossed with each pose  ·  reference 3072  ·  no outcome-based actor inputs",
)
f = fig(
    5,
    "The visual reader stayed nearly flat under pressure",
    "Three paired checkpoints were probed with newly fitted readers. The earlier rotation acquisition criterion was never met.",
)
l, r = axes(f)
d1 = read("readers")
d2 = read("robustness")
dots(
    l,
    [
        d1[d1.method == t].success
        for t in ["start", "ordinary_96", "press_96", "ordinary_160", "press_160"]
    ],
    ["Initial", "Ordinary 96", "Pressure 96", "Ordinary 160", "Pressure 160"],
    "Refitted ranking reader",
    "Success (%)",
    d1[d1.method == "start"].success.mean() * 100,
)
dots(
    r,
    [
        d2[(d2.method == t) & (d2.variant == v)].success
        for t in ["cpa", "mse"]
        for v in ["base", "swap", "light"]
    ],
    ["CPA", "Swap", "Lighting", "MSE", "Swap", "Lighting"],
    "Visual interventions",
    "Success (%)",
    get("paired", "release").mean() * 100,
)
save(
    f,
    "visual",
    "Exchanging the extra visual input between poses changed about 5% of CPA decisions. Lighting changed about 25%.\nThe evidence supports sensitivity to visual inputs but does not establish acquisition, selective loss or recovery.",
    "256 shifted roots  ·  3 fits shown as dots  ·  96 exposure updates plus 64 ordinary  ·  dashed initial reader and release  ·  fixed proposals",
)
f = fig(
    6,
    "Multiple winning actions exposed the largest weakness",
    "Mean regret over feasible choices. Each cell averages two code widths with eight matched initializations per width.",
)
z = read("synthetic")
a = (
    z.groupby(["case", "method"])
    .regret.mean()
    .unstack()[["mse", "rank", "cpa", "common", "worst", "frozen", "shuffle"]]
)
sd = z.groupby(["case", "method"]).regret.std().unstack()[a.columns]
ax = f.add_axes([0.16, 0.235, 0.775, 0.46])
ax.imshow(a, cmap="Blues", aspect="auto", vmin=0, vmax=0.46)
ax.set_xticks(
    range(7), ["MSE", "Rank", "CPA", "Mean only", "Worst", "Masked", "Shuffle"]
)
ax.xaxis.tick_top()
ax.set_yticks(range(len(a)), a.index)
for i, row in enumerate(a.values):
    for j, x in enumerate(row):
        color = "white" if x > 0.27 else ink
        ax.text(
            j,
            i,
            f"{x:.3f} ±{sd.iloc[i,j]:.2f}",
            ha="center",
            va="center",
            color=color,
            fontsize=9,
            fontfamily="monospace",
        )
        if j == row.argmin():
            ax.plot(
                [j - 0.4, j + 0.4],
                [i + 0.32, i + 0.32],
                lw=2,
                color=teal if x < 0.27 else "white",
            )
save(
    f,
    "synthetic",
    "The masked control removes object access by construction. On the linear task CPA benefited from observing the object.\nMSE had lower mean regret on all six object-informative tasks. The hidden case supplies no object information.",
    "896 fits  ·  512 train and 256 test roots per case  ·  240 updates  ·  mean ± sample SD across 16 fits  ·  row minimum underlined",
)
f = fig(
    7,
    "The online evaluator confirms the performance loss",
    "Three training checkpoints, each evaluated on the same 300 archived slots. The release was evaluated previously.",
)
l, r = axes(f)
ev = read("official")
order = [
    ("cpa", "raw"),
    ("setloss", "margin"),
    ("cpa", "direct"),
    ("setloss", "direct"),
]
gr = [
    ev.query("method==@a and mode==@k").groupby("seed").sum(numeric_only=True)
    for a, k in order
]
labels = ["CPA search", "Set selected", "CPA direct", "Set direct"]
dots(
    l,
    [v.success / 300 for v in gr],
    labels,
    "Online success",
    "Success (%)",
    gr[0].release.mean() / 3,
)
dots(
    r,
    [(v.gain - v.lost) / 300 for v in gr],
    labels,
    "Net change from release",
    "Percentage points",
    0,
)
save(
    f,
    "online",
    "The release won 766 of 900 trials. CPA search won 689 and its single-pass student won 615. Search scores eight actions.\nThe student predicts a transform directly. Across the four policies, online and cached choices differed twice in 3,600 trials.",
    "Archived PushT  ·  100 slots each for evaluation seeds 0, 1 and 42  ·  dots show 3 checkpoint rates  ·  dashed release  ·  fixed continuation",
)
f = fig(
    8,
    "Learned proposals helped several scorers together",
    "A different pool of eight plans from archived learned actors, holding the reference, scorer weights and continuation fixed.",
)
l, r = axes(f)
bank = read("learned")
for dom, ax, title in [
    ("paired", l, "Shifted pairs"),
    ("native", r, "New native starts"),
]:
    b = bank[(bank.domain == dom) & (bank["mode"] == "raw")]
    y = np.load(W / ("bank0.npz" if dom == "paired" else "bank1.npz"))["y"]
    groups = [
        b[b.method == k].success.values
        for k in ["cpa", "mse", "frozen", "rank", "setloss"]
    ] + [[y.mean(0).max()], [y.max(1).mean()]]
    dots(
        ax,
        groups,
        ["CPA", "MSE", "Frozen CPA", "Rank", "Set loss", "Best fixed", "Oracle"],
        title,
        "Success (%)",
        y[:, 0].mean() * 100,
    )
save(
    f,
    "learned",
    "On shifted pairs CPA reached 30.60%, with set loss at 31.18%. On ordinary starts CPA rescued 41 and lost 40 across\nthree fits. MSE and frozen CPA each reached 87.43%. This comparison uses one generator family and remains exploratory.",
    "512 rows per panel  ·  release 3072 dashed  ·  3 raw score fits  ·  best fixed actor chosen in hindsight  ·  same 25 + 25 actions",
)
pdf.close()
