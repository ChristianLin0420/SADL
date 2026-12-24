"""Decision evidence, paired contrasts and optimization diagnostics."""

from .analyze import *
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def rows(k):
    return list(csv.DictReader(open(O / f"{k}.csv")))


ink = "#143147"
green = "#00776C"
rust = "#C1512B"
blue = "#376BA0"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#BED0D3",
        "xtick.color": ink,
        "ytick.color": ink,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)


def save(fig, k):
    for ext in ["pdf", "png"]:
        fig.savefig(O / f"{k}.{ext}", dpi=180, bbox_inches="tight", pad_inches=0.12)


def title(ax, s):
    ax.set_title(s, loc="left", pad=13, fontweight="bold", fontsize=12, color=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="x", c="#E2EAED", lw=0.8)


def main():
    means = {a["mode"]: a for a in rows("summary")}

    def value(k, j):
        return 100 * float(means[k][j])

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11.5, 3.7), gridspec_kw={"width_ratios": [1.08, 1]}
    )
    fig.subplots_adjust(wspace=0.52)
    title(a, "A    Physical success on paired poses")
    keys = ["original_B", "B", "ordinary", "direct", "CPA", "H"]
    labels = ["Original B", "Pooled B", "Ordinary", "Direct rank", "CPA", "H1"]
    for j, k in enumerate(keys):
        v = value(k, "matched")
        a.barh(
            j,
            v,
            color=(
                green if k == "CPA" else blue if k in ["original_B", "B"] else "#90ACBC"
            ),
            height=0.6,
        )
        a.text(v + 1, j, f"{v:.1f}%", va="center", fontweight="bold")
    a.set_yticks(range(6), labels)
    a.set_ylim(5.6, -0.6)
    a.set_xlim(0, 55)
    a.set_xlabel("Success (%)")
    a.axvline(34.5337, c=rust, ls="--", lw=1.2)
    a.text(34.53, -0.56, "Uniform", color=rust, ha="center", fontsize=9)
    title(b, "B    CPA gain on natural starts")
    b.axvline(0, color=ink, lw=1)
    b.axvline(3, color=rust, lw=1.2, ls="--")
    b.text(3, -0.51, "+3 pp target", fontsize=9, ha="center", color=rust)
    refs = ["B", "ordinary", "direct", "H"]
    for i, k in enumerate(refs):
        row = next(
            r
            for r in rows("contrasts")
            if r["ref"] == k and r["endpoint"] == "natural" and r["method"] == "CPA"
        )
        v, lo, hi, sl, sh = [
            100 * float(row[t]) for t in ("diff", "lo", "hi", "simlo", "simhi")
        ]
        b.plot([sl, sh], [i, i], lw=1.5, color="#809AA7")
        b.plot([lo, hi], [i, i], lw=4, color=green)
        b.scatter([v], [i], s=55, color=ink, zorder=3, edgecolor="white")
        b.text(v, i - 0.16, f"{v:+.2f}", va="bottom", ha="center", fontsize=9)
    b.set_yticks(range(4), ["vs pooled B", "vs ordinary", "vs direct rank", "vs H1"])
    b.set_ylim(3.45, -0.55)
    b.set_xlim(-12, 10)
    b.set_xlabel("Gain (percentage points)")
    save(fig, "evidence")
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.2]}
    )
    fig.subplots_adjust(wspace=0.41)
    title(a, "A    Training objectives")
    for i, name, color in [
        (0, "Selection + anchor", green),
        (1, "Assignment + anchor", blue),
    ]:
        lines = []
        for s in S:
            h = read(O / f"{s}_CPA_fit.json")["updates"]
            v = np.array([h[0]["before"][i]] + [q["after"][i] for q in h])
            lines.append(v / v[0] * 100)
        l = np.array(lines)
        a.plot(l.mean(0), lw=2, color=color, label=name)
        a.fill_between(range(65), l.min(0), l.max(0), color=color, alpha=0.13)
    a.set_xlabel("Accepted step")
    a.set_ylabel("% of initial loss")
    a.set_xlim(0, 64)
    a.legend(frameon=False, fontsize=8.5)
    title(b, "B    Matched regret")
    for i, (k, t) in enumerate(
        [("selection", "Selection"), ("assignment", "Assignment")]
    ):
        for j, (key, col) in enumerate([("ordinary", blue), ("CPA", green)]):
            v = value(key, k)
            x = i + (j - 0.5) * 0.4
            b.bar(
                x,
                v,
                width=0.36,
                color=col,
                label=["Ordinary", "CPA"][j] if i == 0 else None,
            )
            b.text(x, v + 0.6, f"{v:.2f}", ha="center", fontsize=9)
    b.set_xticks([0, 1], ["Selection", "Assignment"])
    b.set_ylim(0, 36)
    b.legend(frameon=False, fontsize=9)
    b.set_ylabel("Lost success (pp)")
    title(c, "C    Distribution shifts")
    for i, (k, name, col) in enumerate(
        [("B", "Pooled B", blue), ("CPA", "CPA", green), ("H", "H1", "#9471A6")]
    ):
        vals = [value(k, j) for j in ["matched", "tint", "damped"]]
        c.bar(np.arange(3) + (i - 1) * 0.23, vals, width=0.21, color=col, label=name)
    c.set_xticks(range(3), ["Original", "Tint", "Damping"])
    c.set_ylim(0, 58)
    c.set_ylabel("Success (%)")
    c.legend(frameon=False, ncol=3, fontsize=8, columnspacing=0.7, handlelength=1)
    for i, v in enumerate([34.53, 34.53, 12.87]):
        c.hlines(v, i - 0.38, i + 0.38, color=rust, lw=2, ls="--")
    save(fig, "mechanism")


if __name__ == "__main__":
    main()
