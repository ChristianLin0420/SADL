from analyze import *
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ink = "#142f47"
teal = "#00776C"
blue = "#47769d"
rust = "#c25932"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bbcbd1",
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)


def title(a, k):
    a.set_title(k, loc="left", fontsize=11.5, pad=12, color=ink, fontweight="bold")
    a.set_axisbelow(True)
    a.grid(axis="y", color="#dbe5e8", linewidth=0.8)


def save(fig, k):
    for ext in ["pdf", "png"]:
        fig.savefig(O / (k + "." + ext), bbox_inches="tight", pad_inches=0.12, dpi=170)


def main():
    data = rows("bounds")
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(12, 3.25), gridspec_kw={"width_ratios": [1, 1, 1.28]}
    )
    fig.subplots_adjust(wspace=0.33)
    title(a, "A    Synthetic transition")
    p = rows("phase0") + rows("phase1")
    for mode, label, col in [
        ("available", "Object available", teal),
        ("erased", "Erased", blue),
        ("wrong_pair", "Reversed labels", rust),
    ]:
        r = [
            q
            for q in p
            if q["mode"] == mode
            and float(q["arm_ratio"]) == 0.5
            and float(q["free"]) == 0.5
        ]
        xi = [0, 0.5, 0.9, 1, 1.1, 2]
        means = [
            np.mean([float(q["margin"]) for q in r if float(q["budget_ratio"]) == x])
            for x in xi
        ]
        a.plot(xi, means, color=col, marker="o", ms=4, label=label)
    a.axhline(0.02, lw=1, color=ink, ls="--")
    a.axvline(1, lw=1, color=ink, ls=":")
    a.set_xlabel("Budget / critical budget")
    a.set_ylabel("Worst signed margin")
    a.legend(fontsize=8, frameon=False, loc="lower left")
    title(b, "B    One update per comparison")
    title(c, "C    One shared update")
    for i, (src, name, col) in enumerate(
        [("h", "Preprojection", teal), ("z", "Latent", blue)]
    ):
        f = [
            r
            for r in rows("budget")
            if r["panel"] == "dev"
            and r["protected"] == "1"
            and r["source"] == src
            and int(r["seed"]) >= 7530
        ]
        x = [0.025, 0.1, 0.25, 1]
        y = [[float(t["rate"]) * 100 for t in f if float(t["budget"]) == r] for r in x]
        b.semilogx(x, np.mean(y, 1), "-o", ms=4, color=col, label=name)
        b.fill_between(x, np.min(y, 1), np.max(y, 1), color=col, alpha=0.12)
        rec = [r for r in data if r["source"] == src and int(r["seed"]) >= 7530]
        vals = [
            np.mean([100 * float(t[k]) / 2507 for t in rec])
            for k in ["individual", "ceiling", "actual"]
        ]
        for j, v in enumerate(vals):
            pos = j + 0.36 * (i - 0.5)
            c.bar(pos, v, color=col, width=0.34, label=name if j == 0 else None)
            c.text(pos, v + 1.5, f"{v:.1f}", ha="center", fontsize=9)
    b.set_xticks(x, [".025", ".10", ".25", "1"])
    b.set_xlim(0.02, 1.25)
    b.set_ylim(0, 106)
    b.set_ylabel("Individually feasible (%)")
    b.set_xlabel("Frobenius budget")
    b.legend(frameon=False, fontsize=8)
    c.set_ylim(0, 104)
    c.set_ylabel("Conflict comparisons (%)")
    c.set_xticks(range(3), ["Individual", "Joint upper\nbound", "Achieved"])
    c.legend(frameon=False, ncol=2, fontsize=8)
    save(fig, "capacity")
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(12, 3.25), gridspec_kw={"width_ratios": [1.4, 1, 1]}
    )
    fig.subplots_adjust(wspace=0.36)
    title(a, "A    Natural starts and paired scenes")
    title(b, "B    Orientation over training")
    title(c, "C    Physics and goal changes")

    def getdata(k):
        return {v["method"]: v for v in rows(k)}

    v = getdata("fresh_means")
    for j, (k, label, col) in enumerate(
        [("natural", "Natural", blue), ("matched", "Paired", teal)]
    ):
        names = ["B", "ordinary", "direct", "CPA", "H"]
        vals = [100 * float(v[m][k]) for m in names]
        a.bar(
            np.arange(len(vals)) + 0.36 * (j - 0.5),
            vals,
            color=col,
            width=0.34,
            label=label,
        )
    a.set_xticks(range(5), ["Frozen B", "Ordinary", "Direct", "CPA", "H1"], rotation=15)
    a.legend(frameon=False, ncol=2)
    a.set_ylim(0, 70)
    a.set_ylabel("Success (%)")
    for i, s in enumerate(range(7530, 7534)):
        z = {
            q["method"]: float(q["rotation"])
            for q in rows("fresh_sweeps")
            if int(q["seed"]) == s
        }
        b.plot(
            range(3),
            [z["A"], z["B"], z["CPA"]],
            "-o",
            color=teal,
            alpha=0.68,
            ms=4,
            label="CPA" if i == 0 else None,
        )
        b.plot(
            [1, 2],
            [z["B"], z["H"]],
            ":s",
            color=blue,
            ms=4,
            label="H1" if i == 0 else None,
        )
    b.legend(frameon=False, ncol=2, fontsize=8)
    b.margins(y=0.25)
    b.set_xlim(-0.2, 2.2)
    b.set_xticks(range(3), ["Acquired", "Incumbent", "After"])
    b.set_ylabel("Normalized error (lower is better)")
    for i, (k, col) in enumerate([("B", blue), ("CPA", teal), ("H", rust)]):
        c.bar(
            np.arange(4) + (i - 1) * 0.25,
            [100 * float(v[k][r]) for r in ["matched", "physics", "goal", "joint"]],
            color=col,
            width=0.24,
            label={"B": "B", "H": "H1"}.get(k, k),
        )
    c.legend(frameon=False, ncol=3, fontsize=8, handlelength=1)
    c.set_xticks(range(4), ["Original", "Physics", "Goal", "Both"], rotation=15)
    c.set_ylabel("Success (%)")
    c.set_ylim(0, 62)
    save(fig, "decisions")


if __name__ == "__main__":
    main()
