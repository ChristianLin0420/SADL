"""Standalone publication figures from the archived CSVs and trial trajectories."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .design import ROOT

COLORS = {"base": "#545F71", "matched": "#177A74", "random": "#BD754A"}
LABELS = {"base": "Standard CEM", "matched": "Matched snippets", "random": "Random snippets"}
ARM_LABELS = {"A": "SVReg", "L": "Late H1", "C": "Shuffled H1"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 12,
        "axes.labelsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#283548", "text.color": "#233044",
        "xtick.color": "#424E5E", "ytick.color": "#424E5E", "grid.color": "#E4EAF0",
        "legend.frameon": False, "savefig.facecolor": "white",
        "svg.fonttype": "none",
    })


def finish(fig, path, note):
    fig.text(.015, .014, note, ha="left", color="#5E6979", fontsize=8.3, wrap=True)
    bottom = .12 if path.name.endswith("coverage") else .07
    fig.tight_layout(rect=(0, bottom, 1, .97))
    for ext in ("png", "svg"):
        fig.savefig(path.with_suffix("." + ext), dpi=180)
    plt.close(fig)


def frame(axis, axis_name):
    axis.set_axisbelow(True)
    axis.grid(axis=axis_name, linewidth=.7)


def ci_dot(ax, y, row, color):
    x = row["difference"] * 100
    lo, hi = row["lo"] * 100, row["hi"] * 100
    ax.hlines(y, lo, hi, color=color, lw=2)
    ax.plot(x, y, "o", color=color, ms=6)


def control(summary, directory):
    entries = [r for r in summary["control"] if r["metric"] == "success" and r["arm"] == "L"]
    entries.sort(key=lambda x: (x["direction"] != "lift", x["mode"] != "matched"))
    if not entries:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.65), gridspec_kw={"width_ratios": [1.05, 1.2]})
    stage = summary["phase"]
    eligible = [r for r in entries if r["mode"] == "matched"]
    for i, r in enumerate(eligible):
        direction = r["direction"].title()
        axes[0].bar(i - .16, 100 * r["base"], width=.29, color=COLORS["base"],
                    label=LABELS["base"] if i == 0 else None)
        axes[0].bar(i + .16, 100 * r["alternative"], width=.29, color=COLORS["matched"],
                    label=LABELS["matched"] if i == 0 else None)
        for offset, kind in ((-.16, "base"), (.16, "alternative")):
            y = 100 * r[kind]
            axes[0].text(i + offset, y + 1.5, f"{y:.1f}", ha="center", fontsize=9)
    axes[0].set_xticks(np.arange(len(eligible)), [x["direction"].title() for x in eligible])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Closed-loop first hits (%)")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].set_title("Late H1 success within 50 actions", loc="left", weight="bold")
    for i, r in enumerate(entries):
        ci_dot(axes[1], i, r, COLORS[r["mode"]])
    axes[1].set_yticks(range(len(entries)), [f"{r['direction'].title()} · {r['mode']}" for r in entries])
    axes[1].axvline(0, color="#718093", lw=1)
    axes[1].axvline(5, color="#7C8E63", lw=1, ls="--")
    axes[1].axvline(-3, color="#BB8467", lw=1, ls=":")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Change from standard CEM (percentage points)")
    axes[1].set_title("Paired policy effect and 95% interval", loc="left", weight="bold")
    frame(axes[0], "y")
    frame(axes[1], "x")
    count = eligible[0] if eligible else entries[0]
    description = "Development" if stage == "val" else "Confirmation"
    finish(fig, directory / f"{stage}_01_downstream",
           f"{description} · {count['seeds']} checkpoint seeds, {count['goals']} goals per direction · crossed bootstrap · dashed +5 pp lift target, dotted −3 pp lower margin · GPU 0")


def coverage(frame_data, exact, stage, directory):
    if frame_data.empty and exact["measured"] == 0:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0))
    a = frame_data[(frame_data.step == 0) & (frame_data.direction == "lift")]
    metric = ["transient_coverage", "terminal_coverage", "elite_hit", "mean_hit"]
    labels = ["Any-time hit\nin scored bank", "Terminal hit\nin scored bank", "Terminal hit\nin elites", "Terminal hit\nfor final mean"]
    modes = [m for m in COLORS if (a["mode"] == m).any()]
    # Only compare the physics subset shared by the available policies.
    if modes:
        p = a.pivot_table(index=["seed", "task"], columns="mode", values=metric)
        p = p.dropna(subset=[(k, m) for k in metric for m in modes])
        if len(p):
            for i, m in enumerate(modes):
                values = [100 * p[(k, m)].mean() for k in metric]
                x = np.arange(4) + (i - (len(modes) - 1)/2) * .22
                axes[0].bar(x, values, width=.2, color=COLORS[m], label=LABELS[m])
                for xi, value in zip(x, values, strict=True):
                    axes[0].text(xi, value + 1.5, f"{value:.0f}", ha="center", fontsize=8)
            fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center",
                       bbox_to_anchor=(.27, .055), fontsize=8.5)
            axes[0].set_title(f"Full replay · {len(p)} paired seed–goal rows", loc="left", weight="bold")
    axes[0].set_xticks(np.arange(4), labels, fontsize=8.3)
    axes[0].set_ylim(0, 112)
    axes[0].tick_params(axis="x", pad=-1)
    axes[0].set_ylabel("Trials with a 4 cm hit (%)")
    bars = [exact.get("base", exact.get("observed_base")), exact.get("alternative", exact.get("observed_alternative"))]
    if all(x is not None for x in bars):
        for i, value in enumerate(bars):
            axes[1].bar(i, value * 100, width=.48, color=list(COLORS.values())[i])
            axes[1].text(i, value * 100 + 1.6, f"{value*100:.1f}", ha="center")
    axes[1].set_xticks([0, 1], [LABELS["base"], LABELS["matched"]])
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Scored banks with a terminal hit (%)")
    state = "Complete audit" if exact["measured"] == exact["possible"] else "Audit in progress"
    axes[1].set_title(f"{state} · {exact['paired_observed']} paired rows", loc="left", weight="bold")
    for ax in axes:
        frame(ax, "y")
    footer = "Late H1 · matched starts · 8 × 160 scored proposals · terminal hit at action 25 · GPU 0"
    if "difference" in exact:
        footer += (f"  |  Paired terminal coverage gain {100*exact['difference']:+.1f} pp "
                   f"[{100*exact['lo']:+.1f}, {100*exact['hi']:+.1f}]")
    finish(fig, directory / f"{stage}_02_candidate_coverage", footer)


def trajectories(data, root, phase, directory):
    if data.empty:
        return
    pivot = data[(data.arm == "L") & (data.direction == "lift")].pivot_table(
        index=["seed", "task"], columns="mode", values="success")
    if not {"base", "matched"} <= set(pivot.columns):
        return
    classes = [(0, 1, "Gain in first-hit success"), (0, 0, "Both planners miss")]
    examples = []
    for u, v, label in classes:
        selected = pivot[(pivot.base == u) & (pivot.matched == v)].sort_index()
        if len(selected):
            examples.append((selected.index[0], label))
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 2, figsize=(10.8, 3.15 * len(examples)), squeeze=False)
    for (item, title), (height, distance) in zip(examples, axes, strict=True):
        seed, task = item
        for mode in ("base", "matched"):
            with np.load(root / f"{phase}_{seed}_L_{mode}/trial.npz") as obj:
                k = np.flatnonzero(obj["tasks"] == task).item()
                tr = obj["tr"][k]
                goal = obj["goal"][k]
                start = obj["start"][k]
            tt = np.arange(51)
            p = np.concatenate([start[None], tr], axis=0)
            height.plot(tt, (p[:, 2] - start[2]) * 100, lw=1.6, color=COLORS[mode], label=LABELS[mode])
            distance.plot(tt, np.linalg.norm(p - goal, axis=1) * 100, lw=1.6, color=COLORS[mode])
        height.axhline((goal[2] - start[2]) * 100, color="#7F8999", ls="--", lw=1)
        distance.axhline(4, color="#7F8999", ls="--", lw=1)
        height.set_title(f"{title} · seed {seed}, goal {task}", loc="left", weight="bold")
        height.set_ylabel("Cube rise (cm)")
        distance.set_ylabel("3D goal error (cm)")
        height.legend(fontsize=8.5)
        for ax in (height, distance):
            ax.set_xlim(0, 50)
            ax.set_xlabel("Executed primitive actions")
            frame(ax, "y")
    finish(fig, directory / f"{phase}_03_examples",
           "First seed–goal pair in sorted order for each outcome class · curves stop at first hit or action 50 · dashed line shows target height or 4 cm success radius · GPU 0")


def interaction(summary, directory):
    entries = [r for r in summary["control"] if r["direction"] == "lift" and r["mode"] == "matched" and r["metric"] == "success"]
    if len(entries) < 3:
        return
    entries.sort(key=lambda r: "ALC".index(r["arm"]))
    fig, ax = plt.subplots(figsize=(8.3, 3.1))
    for y, r in enumerate(entries):
        ci_dot(ax, y, r, COLORS["matched"] if r["arm"] == "L" else COLORS["base"])
    for j, r in enumerate(summary["interactions"], start=3):
        ci_dot(ax, j, r, "#8E6B48")
    names = [ARM_LABELS[r["arm"]] for r in entries]
    names.extend(f"Late H1 gain minus {ARM_LABELS[r['control']]} gain" for r in summary["interactions"])
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.axvline(0, color="#718093", lw=1)
    ax.set_xlabel("Lift success effect (percentage points)")
    ax.set_title("Proposal gains and representation interactions", loc="left", weight="bold")
    frame(ax, "x")
    finish(fig, directory / f"{summary['phase']}_04_interactions",
           "Paired crossed 95% pointwise intervals · same router and proposal library for all representations · GPU 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["val", "test"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis")
    args = parser.parse_args()
    style()
    args.out.mkdir(exist_ok=True, parents=True)
    source = args.root / "analysis"
    summary = json.loads((source / f"{args.phase}_summary.json").read_text())
    control(summary, args.out)
    interaction(summary, args.out)
    physics = source / f"{args.phase}_physics.csv"
    if physics.exists():
        coverage(pd.read_csv(physics), summary["terminal_coverage_gate"], args.phase, args.out)
    trials = source / f"{args.phase}_trials.csv"
    if trials.exists():
        trajectories(pd.read_csv(trials), args.root, args.phase, args.out)


if __name__ == "__main__":
    main()
