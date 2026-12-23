"""Rebuild publication figures from the archived measurements."""

from .mechanism import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ink = "#17324d"
teal = "#00887a"
orange = "#c04a29"
grey = "#64788b"
gold = "#b18721"
blue = "#4777b8"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bcc7d1",
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.titlesize": 11,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.axisbelow": True,
        "grid.color": "#e3e9ed",
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
    }
)


def finish(fig, n):
    for ax in fig.axes:
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="y")
    fig.tight_layout(pad=1.25, w_pad=2.1, h_pad=1.65)
    for t in ["png", "pdf"]:
        fig.savefig(O / f"{n}.{t}", dpi=185, bbox_inches="tight")
    plt.close(fig)


def frame(n):
    return pd.read_csv(O / f"{n}.csv", dtype={"arm": str, "key": str})


def title(a, t):
    a.set_title(t, loc="left", pad=10)


def first():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.6, 3.5))
    data = frame("paths")
    for r, co in zip([0.5, 1, 1.1, 2], [grey, blue, teal, orange]):
        x = data.query("ratio==@r and a==1 and g==1 and init>0 and v0==0")
        a.plot(x.i, x.u, "o-", color=co, ms=4, label=f"{r:.1f}")
    a.set_yscale("log")
    a.set(xlabel="Gradient steps", ylabel="Amplitude (log scale)")
    a.legend(
        title="Strength",
        frameon=False,
        ncol=2,
        fontsize=8,
        title_fontsize=8,
        loc="lower left",
    )
    title(a, "A   Learned head near zero")
    z = frame("signal")
    for k, co in [("cue", teal), ("grid", blue)]:
        x = z.query("kind==@k")
        b.scatter(1000 * x.pred, 1000 * x.heldout, s=12, c=co, alpha=0.4, label=k)
    b.plot([0, 22], [0, 22], "--", color=grey, lw=1)
    b.set(xlabel="Predicted decrease × 1,000", ylabel="Held-out decrease × 1,000")
    title(b, "B   A single visual update")
    b.legend(frameon=False, fontsize=9)
    d = (
        frame("synthetic_paired")
        .query('case=="lost"')
        .pivot(index="method", columns="metric", values="vsH1")
    )
    for name, label, col, offset in [
        ("project", "CPA", orange, (-7, 9)),
        ("direct", "Direct", blue, (-35, 9)),
        ("replay", "Replay", teal, (-55, 10)),
        ("random", "Recycle", grey, (6, 3)),
    ]:
        r = d.loc[name]
        c.scatter(-r.cpa, -r.regret * 1000, color=col, s=50)
        c.annotate(
            label,
            (-r.cpa, -r.regret * 1000),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
        )
    c.axhline(0, color=grey, lw=0.8)
    c.axvline(0, color=grey, lw=0.8)
    c.set(
        xlim=(-3.5, 0.75),
        ylim=(-4, 22),
        xlabel="Response MSE reduction vs H1",
        ylabel="Regret reduction × 1,000",
    )
    title(c, "C   Synthetic full loss, 20 seeds")
    finish(fig, "mechanism")


def pressure():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.8, 3.8))
    d = frame("branches").query('layer=="Z"')
    for k, col, name in [
        ("100", blue, "Low"),
        ("101", orange, "High"),
        ("H", teal, "Cue-free H1"),
    ]:
        y = d[d.key == k].rotation.to_numpy()
        a.plot(np.arange(4), y, "o-", lw=1.2, ms=5, c=col, label=name)
    a.scatter(
        np.arange(4),
        d[d.key == "A"].rotation,
        marker="x",
        s=40,
        c=ink,
        label="Acquired",
    )
    a.set(
        ylabel="Rotation error",
        xticks=range(4),
        xticklabels=range(7540, 7544),
        xlabel="Development seed",
        ylim=(0.2, 0.49),
    )
    a.legend(frameon=False, ncol=2, fontsize=8, loc="lower left")
    title(a, "A   Heavy clips without object cues")
    q = frame("effects").iloc[[1, 2, 3, 5, 4, 6, 7, 8]]
    labels = [
        "Pressure, primary",
        "Pressure, pooled",
        "Keep cues",
        "Heavy clips",
        "Cues × pressure",
        "Clips × pressure",
        "Clips × cues",
        "All three",
    ]
    for i, r in enumerate(q.itertuples()):
        col = orange if i in [0, 3] else ink
        b.plot([r.lo, r.hi], [i, i], color=col, lw=1.5)
        b.scatter(r.mean, i, color=col, s=28)
    b.axvline(0, ls="--", lw=0.9, c=grey)
    b.set(yticks=range(8), yticklabels=labels, xlabel="Change in rotation error")
    b.invert_yaxis()
    b.tick_params(axis="y", labelsize=8)
    title(b, "B   Factorial contrasts")
    x = frame("outcomes")
    x = x[x.seed == 7540].set_index("arm")
    for t, label, co in [
        ("base", "High → H1", ink),
        ("weak", "Low → H1", blue),
        ("fixed", "High → CPA", orange),
        ("replay", "High → replay", teal),
    ]:
        y = x.loc[
            ["A", "100" if t == "weak" else "101", t + "_on", t + "_off"], "rotation"
        ]
        c.plot(range(4), y, marker="o", lw=1.7, c=co, ms=4, label=label)
    c.set(
        xticks=range(4),
        xticklabels=["A", "B", "+256", "+512"],
        ylabel="Separate rotation error",
        xlabel="Auxiliary ends at +256",
        ylim=(0.29, 0.55),
    )
    c.legend(frameon=False, ncol=2, fontsize=8, loc="lower left")
    title(c, "C   Independent paths, seed 7540")
    finish(fig, "pressure")


def performance():
    d = frame("outcomes")
    d = d[d.seed == 7540].set_index("arm")
    keys = "base fixed learn replay direct directlearn distill grid unproj random shuffle weak".split()
    labels = [
        "H1",
        "Fixed CPA",
        "Learned CPA",
        "Replay",
        "Direct",
        "Direct learned",
        "Pair distillation",
        "Grid CPA",
        "Unprojected",
        "Random map",
        "Shuffled",
        "Low → H1",
    ]
    y = d.loc[[k + "_off" for k in keys]]
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1, 1.1, 1.05]}
    )
    colors = [ink, orange, blue, teal] + [grey] * 8
    for ax in (a, b, c):
        ax.set(
            yticks=range(len(y)),
            yticklabels=labels if ax == a else [],
            ylim=(11.7, -0.65),
        )
        ax.tick_params(axis="y", labelsize=9)
    for ax, metric, t in [
        (a, "rotation", "A   Rotation error ↓"),
        (b, "natural", "B   Natural success ↑"),
    ]:
        ax.axvline(y[metric].iloc[0], ls="--", lw=0.9, c=ink)
        for i, val in enumerate(y[metric]):
            ax.scatter(val, i, color=colors[i], s=38)
        title(ax, t)
    b.xaxis.set_major_formatter(PercentFormatter(1, 1))
    a.set_xlabel("Separate paths")
    b.set_xlabel("512 matched starts")
    ef = frame("paired").query('vs=="base_off" and metric=="natural"').set_index("arm")
    for i, k in enumerate(y.index[1:], 1):
        r = ef.loc[k]
        c.barh(i, -r.losses, 0.52, color=orange)
        c.barh(i, r.wins, 0.52, color=teal)
        for s, v in [(-1, r.losses), (1, r.wins)]:
            c.text(
                s * (v + 4),
                i,
                str(v),
                va="center",
                ha="left" if s > 0 else "right",
                fontsize=8,
            )
    c.axvline(0, color=ink, lw=0.9)
    c.set(
        xlim=(-120, 120),
        xlabel="Losses                 Wins",
        xticks=[-100, -50, 0, 50, 100],
        xticklabels=["100", "50", "0", "50", "100"],
    )
    title(c, "C   Changed outcomes vs H1")
    finish(fig, "performance")


def trends():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.6, 3.5))
    for k, label, col in [
        ("100", "Low pressure", blue),
        ("101", "High pressure", orange),
    ]:
        frames = []
        for s in range(7540, 7544):
            d = read(O / f"trajectory_{s}_{k}.json")
            assert d["drift"] == 0
            frames.append(pd.DataFrame(d["rows"]))
        for ax, v in [(a, "cue_frozen"), (b, "cue_refit")]:
            rows = np.stack([d[v] for d in frames])
            ax.plot(frames[0].step, rows.mean(0), marker="o", ms=3, c=col, label=label)
            ax.fill_between(
                frames[0].step, rows.min(0), rows.max(0), color=col, alpha=0.1
            )
            ax.set(
                xlabel="Backbone updates",
                ylabel="Cross-bank squared error",
                xticks=[768, 832, 896, 960, 1024],
            )
            ax.tick_params(axis="x", labelsize=8)
    title(a, "A   Fixed response map")
    title(b, "B   Refit linear readout")
    a.legend(frameon=False, fontsize=8)
    f = frame("feedback").set_index("arm")
    for name, co in [
        ("base", ink),
        ("fixed", orange),
        ("learn", blue),
        ("replay", teal),
    ]:
        bar = (
            f.loc[name + "_off", ["replay", "suffix", "renew"]].to_numpy().astype(float)
        )
        c.plot(range(3), bar / 128, "o-", c=co, ms=4, label=name)
    c.set(
        xticks=range(3),
        xticklabels=["Replay", "Suffix", "Fresh bank"],
        ylabel="Success, 128 starts",
    )
    c.yaxis.set_major_formatter(PercentFormatter(1, 0))
    title(c, "C   Feedback sensitivity")
    c.legend(
        frameon=False,
        ncol=2,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.49),
    )
    finish(fig, "trajectory")


def null():
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(12.6, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.15]}
    )
    x = frame("null")
    for ax, kind, name in [
        (a, "cue", "A   Visual moments"),
        (b, "grid", "B   Spatial grid"),
    ]:
        f = (
            x[x.kind == kind]
            .groupby("mode")[["drop", "shrink", "align"]]
            .mean()
            .loc[["matched", "permuted", "zero", "targetonly"]]
            * 1000
        )
        for off, v, color, label in [
            (-0.15, "shrink", blue, "Shrinkage"),
            (0.15, "align", orange, "Alignment"),
        ]:
            ax.bar(np.arange(4) + off, f[v], 0.27, color=color, label=label)
        ax.scatter(range(4), f["drop"], c=ink, s=24, label="Total", zorder=4)
        ax.axhline(0, color=grey, lw=0.9)
        ax.set(
            xticks=range(4),
            xticklabels=["Matched", "Permuted", "Zero", "Target\nterm"],
            ylim=(-2, 13.8),
        )
        ax.tick_params(axis="x", labelsize=8)
        title(ax, name)
    a.set_ylabel("Loss reduction × 1,000")
    a.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        fontsize=8,
        columnspacing=0.7,
        handlelength=1,
    )
    wide = (
        x.pivot(index=["seed", "kind", "k", "i"], columns="mode", values="drop") * 1000
    )
    c.plot([-1, 31], [-1, 31], lw=1.1, ls="--", color=grey)
    c.scatter(
        wide.zero,
        wide.matched,
        c=np.where(wide.matched > wide.zero, teal, grey),
        s=10,
        alpha=0.62,
    )
    c.text(
        0.03, 0.94, "Matched wins 36 / 384", transform=c.transAxes, va="top", fontsize=9
    )
    c.set(xlabel="Zero-target decrease × 1,000", ylabel="Matched decrease × 1,000")
    title(c, "C   Same step length and test pairs")
    finish(fig, "null")


if __name__ == "__main__":
    first()
    pressure()
    performance()
    trends()
    null()
