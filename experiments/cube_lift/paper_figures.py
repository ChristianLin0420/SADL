"""Render manuscript plots from frozen outcome and audit summaries."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

DOCS = Path("docs/mh_peira")
PAPER = DOCS / "paper"
ARCHIVE = DOCS / "cube_lift/evidence/analysis"
NAMES = {"A": "SVReg", "L": "Late H1", "C": "Shuffled H1"}
INK, GRAY, ACCENT, RULE = "#162b3b", "#74838a", "#007966", "#d8e3e8"

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": INK,
    "axes.titlecolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.edgecolor": RULE, "xtick.major.size": 0, "ytick.major.size": 0,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})


def read(path):
    return json.loads(path.read_text())


def save(fig, name):
    for fmt in ("pdf", "svg", "png"):
        path = PAPER / "figures" / f"{name}.{fmt}"
        fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=.13)
        if fmt == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def style(ax, title, xlabel, xlim, major):
    ax.set_title(title, loc="left", fontweight="bold", pad=11)
    ax.set_xlabel(xlabel, labelpad=5)
    ax.set_xlim(xlim)
    ax.xaxis.set_major_locator(MultipleLocator(major))
    ax.grid(axis="x", color=RULE, alpha=.7, linewidth=.7)
    ax.set_axisbelow(True)


def interval(ax, y, result, color=ACCENT):
    estimate = result["difference"] * 100
    lo, hi = [result[k] * 100 for k in ("lo", "hi")]
    ax.errorbar(estimate, y, xerr=[[estimate - lo], [hi - estimate]], fmt="o", color=color,
                linewidth=1.5, markersize=4.8, capsize=2.5, zorder=4)


def control():
    data = read(ARCHIVE / "test_summary.json")
    coverage = data["terminal_coverage_gate"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.2, 3.0), gridspec_kw={"width_ratios": [.9, 1.15, 1.05]})
    fig.subplots_adjust(left=.095, right=.997, top=.84, bottom=.24, wspace=.51)
    for y, key, color in ((1, "base", GRAY), (0, "alternative", ACCENT)):
        v = coverage[key] * 100
        a.barh(y, v, color=color, height=.4)
        a.text(v - 2 if y == 0 else v + 2, y, f"{v:.1f}%", va="center",
               ha="right" if y == 0 else "left", color="white" if y == 0 else INK, fontweight="bold")
    a.set_yticks([1, 0], ["Standard", "Routed"])
    a.set_ylim(-.55, 1.55)
    style(a, "a  First-solve coverage", "Terminal hits (%)", (0, 100), 25)
    for y, name in zip((2, 1, 0), NAMES):
        row = next(r for r in data["control"] if r["direction"] == "lift"
                   and r["arm"] == name and r["metric"] == "success")
        interval(b, y, row)
    b.axvline(0, color=GRAY, linewidth=1)
    b.set_yticks([2, 1, 0], NAMES.values())
    b.set_ylim(-.6, 2.6)
    style(b, "b  Closed-loop success", "Routed − standard (pp)", (0, 35), 10)
    for y, row in zip((1, 0), data["interactions"]):
        interval(c, y, row, GRAY)
    c.axvline(0, color=GRAY, linewidth=1)
    c.set_yticks([1, 0], ["vs SVReg", "vs shuffled"])
    c.set_ylim(-.55, 1.55)
    style(c, "c  Late H1 lift interaction", "Difference in gains (pp)", (-11, 6), 5)
    fig.text(.095, .04, "GPU 0 · 12 seed families · 40 lift goals in a, 160 in b and c · Points and intervals show paired effects and 95% CIs.", fontsize=8)
    save(fig, "control")


def audit(file):
    data = read(file)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 3.05))
    fig.subplots_adjust(left=.145, right=.97, top=.84, bottom=.27, wspace=.5)
    for y, (arm, label) in zip((2, 1, 0), NAMES.items()):
        row = data["arms"][arm]
        interval(a, y, row["success_effect"])
        b.barh(y + .14, 100 * row["command_diff"] / row["pairs"], height=.22, color=ACCENT,
               label="Two independently run policies" if y == 2 else None)
        b.barh(y - .14, 100 * row["original_command_diff"] / row["pairs"], height=.22, color=GRAY,
               label="Standard replay vs archived" if y == 2 else None)
        for offset, key in ((.14, "command_diff"), (-.14, "original_command_diff")):
            count = row[key]
            b.annotate(str(count), (100 * count / row["pairs"], y + offset), xytext=(4, 0),
                       textcoords="offset points", va="center", fontsize=8)
    lim = max(2.0, max(100 * max(x["original_command_diff"], x["command_diff"]) / x["pairs"]
                       for x in data["arms"].values()) * 1.34)
    a.axvline(0, color=GRAY, lw=1)
    a.axvline(-3, color=GRAY, lw=1, ls="--")
    a.text(-2.93, -.52, "−3 pp margin", fontsize=7.5)
    for ax in (a, b):
        ax.set_yticks([2, 1, 0], NAMES.values())
        ax.set_ylim(-.66, 2.65)
    extent = max(1.0, *(abs(row["success_effect"][key]) * 120
                        for row in data["arms"].values() for key in ("lo", "hi")))
    style(a, "a  Lower-target success", "Routed − standard (pp)", (min(-3.5, -extent), extent), 1)
    spacing = 1 if lim <= 5 else 2 if lim <= 12 else 5
    style(b, "b  Executed command differences", "Affected pairs (%)", (0, lim), spacing)
    b.legend(frameon=False, loc="upper right", fontsize=7.2)
    fig.text(.145, .025, "GPU 0 · 12 seed families × 160 lower goals per arm · Bars labeled with counts · Crossed 95% CIs.",
             fontsize=8)
    save(fig, "fallback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    control()
    if args.audit:
        audit(args.audit)


if __name__ == "__main__":
    main()
