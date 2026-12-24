"""Rebuild the visual review directly from the checked summaries."""

from pathlib import Path
import pandas as pd, numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

H = Path("docs/mh_peira/conditional/continuation")


def get(name):
    return pd.read_csv(H / (name + ".csv"))


ink = "#152c41"
grey = "#566a7a"
green = "#007768"
red = "#b04429"
blue = "#4863aa"
mpl.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccd5db",
        "xtick.color": grey,
        "ytick.color": ink,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)
pdf = PdfPages(H / "review.pdf")


def page(n, title, sub):
    global f
    f = plt.figure(figsize=(12, 7))
    f.text(
        0.05,
        0.94,
        "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment",
        weight="bold",
        color=green,
    )
    f.text(0.915, 0.94, f"{n:02d}", weight="bold", color=green)
    f.text(0.05, 0.85, title, weight="bold", fontsize=19)
    f.text(0.05, 0.80, sub, color=grey, fontsize=11)
    return [f.add_axes([x, 0.29, 0.295, 0.40]) for x in [0.163, 0.646]]


def end(key, body, foot):
    f.text(0.05, 0.126, body, fontsize=11, linespacing=1.4)
    f.text(0.05, 0.04, foot + "   ·   2 × NVIDIA L20Y", fontsize=8.8, color=grey)
    pdf.savefig(f)
    f.savefig(H / (key + ".png"), dpi=140)
    plt.close(f)


def dot(ax, table, names, title, unit, ref=0, prec=2):
    ax.set_title(title, pad=13, loc="left")
    ax.axvline(ref, color=grey, lw=1, ls="--")
    for i, (v, l, h) in enumerate(table):
        col = green if v > ref else red
        ax.plot([l, h], [i, i], color=col, lw=1.6)
        ax.scatter(v, i, c=col, s=38, zorder=4)
        ax.text(
            1.015,
            i,
            f"{v:.{prec}f}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            family="monospace",
            color=col,
            fontsize=9,
        )
    ax.set(
        yticks=range(len(names)),
        yticklabels=names,
        xlabel=unit,
        ylim=(len(names) - 0.55, -0.5),
    )
    ax.margins(x=0.12)


def err(seq):
    x = np.asarray(seq)
    return x.mean(), x.mean() - x.std(ddof=1), x.mean() + x.std(ddof=1)


e = get("effects").query("loss=='centered' and split=='validation'").set_index("method")
keys = ["visual", "token", "history", "oracle_start", "base_hit", "true", "true_hit"]
names = [
    "Thumbnail",
    "Early tokens",
    "Tokens + lag",
    "Start state*",
    "Early hit*",
    "Endpoint*",
    "Both future*",
]
for ax, d in zip(
    page(
        1,
        "Future observations expose the largest gap",
        "Success change relative to the matched reader on each menu. Asterisks indicate privileged information.",
    ),
    ["native", "paired"],
):
    v = e.loc[keys, [d, d + "_lo", d + "_hi"]].values * 100
    dot(ax, v, names, d.capitalize() + " validation", "Success difference (pp)")
end(
    "screen",
    "Only the first three inputs are available at decision time. The achieved future state helps us locate a prediction problem.\nFeeding this state to a live policy before acting would leak the answer.",
    "256 native starts and 256 paired roots  ·  3 fits  ·  5,000 root bootstrap draws, central 90% intervals conditional on fits  ·  centered score loss",
)
a, b = page(
    2,
    "The present-time visual screen failed",
    "Positive values indicate lower centered score error. The screen required a positive lower bound on validation.",
)
for ax, split in [(a, "crossfit"), (b, "validation")]:
    tab = get("effects").query("loss=='centered' and split==@split").set_index("method")
    dot(
        ax,
        tab.loc[keys[:4], ["reduction", "lo", "hi"]].values * 1000,
        names[:4],
        split.capitalize(),
        "Error reduction × 1,000",
    )
end(
    "access",
    "No measured visual path reliably reduced the error of choosing among candidates with different outcomes.\nA small or noisy effect remains possible. History adds a real prior frame only on native starts.",
    "Five folds on 1,024 roots per domain  ·  256 validation roots per domain  ·  3 fits  ·  90% paired root intervals  ·  mixed menus only",
)
t = get("transition")
a, b = page(
    3,
    "Better action-effect prediction has uneven control benefits",
    "Three methods use identical frozen encodings. Each marker shows one validation fit with its own trained reader.",
)
for ax, domain in zip([a, b], ["native", "paired"]):
    w = t.query("split=='validation' and domain==@domain and reader=='raw'")
    for key, label, col, marker in [
        ("frozen", "Original", grey, "o"),
        ("mse", "Endpoint MSE", blue, "s"),
        ("effects", "Action effects", green, "D"),
    ]:
        z = w[w.method == key]
        ax.scatter(
            z.effect_error, 100 * z.success, color=col, marker=marker, label=label, s=43
        )
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.set_title(domain.capitalize() + " validation", loc="left", pad=12)
    ax.set(xlabel="Centered endpoint MSE  (lower is better)", ylabel="Success (%)")
    ax.legend(loc="best", frameon=False, fontsize=8)
end(
    "transition",
    "The largest prediction improvement occurs on paired scenes. In native scenes the correction has little leverage over\nthe original transition. Native variation among the three fits is comparable to the observed mean changes.",
    "256 native starts and 512 paired poses  ·  3 matched fits  ·  512 correction steps, 256 reader steps  ·  full return regression",
)
c = get("contrasts")
for ax, domain in zip(
    page(
        4,
        "Which changes survive five-fold cross-fitting?",
        "Change after fitting the centered transition correction. Both choices use the same reader family and candidate budget.",
    ),
    ["native", "paired"],
):
    arr = []
    labels = []
    for reader, name in [
        ("raw", "Regression"),
        ("factor", "Early + late"),
        ("dist", "Goal distance"),
    ]:
        for s, tag in [("crossfit", "folds"), ("validation", "val")]:
            arr.append(
                c.query(
                    "domain==@domain and split==@s and reader==@reader and method=='effects'"
                )[["delta", "lo", "hi"]].values[0]
                * 100
            )
            labels.append(name + " / " + tag)
    dot(ax, arr, labels, domain.capitalize(), "Success difference (pp)")
end(
    "contrasts",
    "The paired gain repeats for early + late scoring, with a loss on native starts. Goal-distance scoring shows little gain\nacross folds. The two evaluations share training data and use different training sample sizes.",
    "5,000 paired root and reader resamples  ·  descriptive 95% intervals  ·  3 fits  ·  one fixed teacher  ·  dashed line at zero",
)
p = get("path")
a, b = page(
    5,
    "Conditional responses can recover a displaced factor",
    "A controlled rank-two model faces capacity pressure from step 16. Response supervision begins at step 36.",
)
for ax, key, title in [
    (a, "object", "Object readout"),
    (b, "value", "Expected decision value"),
]:
    for method, col, style in [
        ("ordinary", grey, "-"),
        ("direct", blue, "--"),
        ("single", red, ":"),
        ("conditional", green, "-"),
    ]:
        z = p[p.method == method].groupby("step")[key]
        x = z.mean().index.to_numpy()
        y = z.mean().values
        s = z.std().values
        ax.fill_between(x, y - s, y + s, color=col, alpha=0.15, lw=0)
        ax.plot(x, y, color=col, ls=style, lw=1.8, label=method)
    for cut in [16, 36]:
        ax.axvline(cut, color=grey, lw=0.7, ls="--")
    ax.set_title(title, loc="left", pad=12)
    ax.set(
        xlabel="Covariance update",
        ylabel="Held-out R²" if key == "object" else "Mean reward",
    )
    ax.legend(loc="center left", frameon=False, fontsize=8)
end(
    "path",
    "Three recovery curves nearly coincide. Single-response supervision also restores object information. This experiment\nestablishes controlled recovery under an imposed change in prediction weights. It cannot establish visual lock-in.",
    "20 seeds  ·  2,048 training and 2,048 evaluation observations per seed  ·  mean ± 1 SD  ·  independent quadratic decision readout",
)
s = get("synth")
a, b = page(
    6,
    "The error bound often exceeds the available gain",
    "The synthetic process has known expected outcomes. Each point is an average across seeds and action counts.",
)
for ax, w in zip([a, b], [1, 3]):
    z = s.query("width==@w and library=='diverse'")
    keys = ["visible", "delayed", "hidden", "shared", "missing", "stochastic"]
    seq = []
    for name in keys:
        q = z[z["case"] == name]
        seq.append(err(q["info"] - q["budget"]))
    dot(ax, seq, keys, f"Capacity {w}", "Information value minus error budget", prec=3)
end(
    "theory",
    "A positive value would certify improvement over the optimal coarse decision under the stated conditions.\nIn most runs the bound leaves too much uncertainty. The exact finite calculations still satisfy the inequality.",
    "20 seeds × 2 menu sizes per condition  ·  32 branch draws per cell for each fit and calibration  ·  mean ± 1 SD  ·  two distinct sources",
)
a, b = page(
    7,
    "Does controller diversity change the best first action?",
    "All five controllers receive the same prefixes. Oracle gain measures the value of knowing which controller will follow.",
)
for ax, domain in zip([a, b], ["native", "paired"]):
    for i, prefix in enumerate(["", "refresh_"]):
        v = (
            get(prefix + "continuation_value")
            .query("domain==@domain")
            .gap.values.reshape(-1, 1 if domain == "native" else 2)
            .mean(1)
        )
        rng = np.random.default_rng(222)
        lo, hi = np.percentile(
            v[rng.integers(len(v), size=(5000, len(v)))].mean(1) * 100, [2.5, 97.5]
        )
        if i == 0:
            arr = []
        arr.append((100 * v.mean(), lo, hi))
    dot(
        ax,
        arr,
        ["Actor weights", "Replan timing"],
        domain.capitalize(),
        "Oracle gain (pp)",
        prec=3,
    )
end(
    "diversity",
    "For each start, compare the average of controller-specific best returns to the best return averaged over controllers.\nThis diagnostic measures dependence on the next controller. It does not measure dependence on the object.",
    "256 roots per domain  ·  5 uniformly weighted controllers  ·  eight accessible actions  ·  95% root bootstrap intervals  ·  training pilot",
)
a, b = page(
    8,
    "Transfer to the fifth controller",
    "The held-out controller supplies 64 calibration roots per domain. Representation fits see only source responses.",
)
for ax, domain in zip([a, b], ["native", "paired"]):
    labels = []
    arr = []
    for prefix, nm in [("", "Actors"), ("refresh_", "Timing")]:
        z = get(prefix + "policy").query("domain==@domain and rule=='selected'")
        ref = z.query("method=='direct'").sort_values("seed").success.values
        for rule in ["selected", "random_mean", "duplicate"]:
            v = (
                get(prefix + "policy")
                .query("domain==@domain and rule==@rule and method=='cond'")
                .sort_values("seed")
                .success.values
            )
            arr.append(err(100 * (v - ref)))
            labels.append(
                nm
                + " / "
                + {
                    "selected": "selected",
                    "random_mean": "random",
                    "duplicate": "duplicate",
                }[rule]
            )
    dot(
        ax,
        arr,
        labels,
        domain.capitalize(),
        "Difference from selected direct model (pp)",
    )
end(
    "transfer",
    "The reference predicts both responses directly. Conditional models use a separately fitted baseline.\nThese small, shared pilot splits are exploratory and cannot support claims about independent visual training.",
    "128 fit, 64 calibration and 64 evaluation roots per domain  ·  mean ± 1 SD over 6 reader seeds  ·  all within original training data",
)
a, b = page(
    9,
    "When does an improved transition change the winner?",
    "Early + late scoring on the same first commands. The original model is the reference for every switch.",
)
rows = []
names = []
for dmn in ["native", "paired"]:
    for method, title in [("mse", "MSE"), ("effects", "Centered")]:
        x = t.query(
            "split=='validation' and domain==@dmn and reader=='factor' and method==@method"
        )
        rows.append(x)
        names.append(dmn.title() + " / " + title)
a.set_title("Rescues and lost wins", pad=12, loc="left")
for i, x in enumerate(rows):
    for name, col, scale in [("rescues", green, 1), ("harm", red, -1)]:
        changes = x[name].values * scale
        a.barh(i, changes.mean(), height=0.45, color=col, alpha=0.7)
        a.scatter(changes, i + np.linspace(-0.12, 0.12, 3), s=15, c=col)
a.axvline(0, color=grey, lw=1)
a.set(
    yticks=range(4),
    yticklabels=names,
    xlabel="Lost wins  ←   starts per fit   →  Rescues",
    ylim=(3.6, -0.6),
)
a.margins(x=0.08)
z = get("switches").query("reader=='factor'").reset_index(drop=True)
b.set_title("First rescue and loss per domain", loc="left", pad=12)
labels = []
for i, r in z.iterrows():
    labels.append(
        r.domain.title() + "  " + ("+" if r.change > 0 else "−") + "\nRow " + str(r.row)
    )
    for j, y in enumerate(str(r.outcomes).zfill(8)):
        b.scatter(j, i, s=465, marker="s", c=green if y == "1" else "#f3dbce")
        b.text(
            j,
            i,
            "B" if j == r.before else "C" if j == r.after else "",
            color="white" if y == "1" else ink,
            ha="center",
            va="center",
            weight="bold",
        )
b.set(
    xticks=range(8),
    yticks=range(4),
    yticklabels=labels,
    xlabel="Candidate index  ·  0 is release",
    xlim=(-0.5, 7.5),
    ylim=(3.55, -0.55),
)
b.tick_params(length=0, pad=6)
end(
    "decisions",
    "Green cells succeeded. B is the original decision and C uses the centered correction. Both corrections rescue more\npaired starts than they lose. Native scenes show the opposite pattern, with a smaller net loss for ordinary MSE.",
    "256 native starts and 512 paired poses  ·  bars are means and dots show 3 fits  ·  first examples in validation order from seed 3072",
)
pdf.close()
