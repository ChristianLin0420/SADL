"""Generate the review tables directly from the frozen study records."""

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.pusht.design import read
from .design import ROOT

ARMS = {"A": "SVReg", "L": "Late H1", "C": "Shuffled H1"}
MODES = {"matched": "Matched snippets", "random": "Random snippets"}


def effect(row, scale=100., digits=2):
    return f"{row['difference'] * scale:+.{digits}f} [{row['lo'] * scale:+.{digits}f}, {row['hi'] * scale:+.{digits}f}]"


def model_table(summary):
    lines = ["| Encoder and proposal | Direction | Standard | Enhanced | Δ points [95% interval] |",
             "|---|---|---:|---:|---:|"]
    for row in summary["control"]:
        if row["metric"] != "success":
            continue
        n = int(row["seeds"] * row["goals"])
        a, b = row["base"], row["alternative"]
        lines.append(f"| {ARMS[row['arm']]} · {MODES[row['mode']]} | {row['direction'].title()} | "
                     f"{round(a*n)}/{n} ({a*100:.2f}%) | {round(b*n)}/{n} ({b*100:.2f}%) | {effect(row)} |")
    return "\n".join(lines)


def table_of_replays(root, phase):
    filename = root / "analysis" / f"{phase}_physics.csv"
    if not filename.is_file():
        return ""
    data = pd.read_csv(filename)
    data = data[(data.step == 0) & (data.direction == "lift")]
    metrics = ("transient_coverage", "terminal_coverage", "elite_hit", "mean_hit", "chosen_prefix_cm",
               "chosen_cm", "best_cm", "mean_bilateral", "mean_peak_cm")
    pivot = data.pivot_table(index=["seed", "task"], columns="mode", values=list(metrics)).dropna()
    if pivot.empty:
        return ""
    lines = [
        f"The detailed first-solve replay table covers {len(pivot)} common checkpoint–goal pairs.",
        "",
        "| Proposal | Any-time coverage | Terminal coverage | Elite hit | Mean hit | Returned prefix error (cm) | Returned terminal error (cm) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ("base", "matched", "random"):
        if (metrics[0], mode) not in pivot:
            continue
        proportions = [int(pivot[(key, mode)].sum()) for key in metrics[:4]]
        errors = [float(pivot[(key, mode)].mean()) for key in metrics[4:6]]
        lines.append(f"| {MODES.get(mode, 'Standard CEM')} | " + " | ".join(
            [f"{x}/{len(pivot)}" for x in proportions] + [f"{x:.2f}" for x in errors]) + " |")
    return "\n".join(lines)


def phase_report(root, phase, summary):
    lines = ["## " + ("Development" if phase == "val" else "Confirmation"), "", model_table(summary), ""]
    route = summary["route"]
    lines.append(
        f"The router activated for {route['lift_routed']}/{route['lifts']} lifts and "
        f"{route['lower_routed']}/{route['lowers']} lower goals. The one-sided exact 95% upper false-route limit "
        f"was {100*route['lower_false_route_upper_95']:.2f}% over independently sampled goals."
    )
    exact = summary["terminal_coverage_gate"]
    count = exact["paired_observed"]
    if exact["measured"] == exact["possible"]:
        lines.extend(["", f"First-solve terminal coverage across {count} late-H1 checkpoint–goal pairs increased "
                      f"from {100*exact['base']:.2f}% to {100*exact['alternative']:.2f}%. The paired change was "
                      f"{effect(exact)} percentage points."])
    else:
        lines.extend(["", f"The terminal audit has scored {exact['measured']}/{exact['possible']} bank labels. "
                      f"The {count} completed pairs are a progress measure. The full-study coverage change is "
                      f"bounded by {100*exact['minimum_gain']:+.1f} to {100*exact['maximum_gain']:+.1f} points "
                      f"over all possible completions."])
    lines.extend(["", table_of_replays(root, phase), ""])
    if summary["matched_vs_random"]:
        lines.extend(["| Matched minus random for late H1 | Δ [95% interval] |", "|---|---:|"])
        for r in summary["matched_vs_random"]:
            if r["direction"] != "lift":
                continue
            measure, scale = {"success": ("Lift success (points)", 100.), "stop_cm": ("Lift stopping error (cm)", 1.),
                              "bilateral_steps": ("Lift bilateral contact (steps)", 1.)}[r["metric"]]
            lines.append(f"| {measure} | {effect(r, scale)} |")
        lines.append("")
    if summary["interactions"]:
        lines.extend(["| Difference in lift gains | Δ points [95% interval] | Adjusted lower endpoint |", "|---|---:|---:|"])
        for r in summary["interactions"]:
            lines.append(f"| Late H1 minus {ARMS[r['control']]} | {effect(r)} | {100*r['lo_bonferroni']:+.2f} |")
        lines.append("")
    for filename in ("01_downstream", "02_candidate_coverage", "03_examples", "04_interactions"):
        name = f"{phase}_{filename}.png"
        if (root / "analysis" / name).is_file():
            lines.extend([f"![{filename[3:].replace('_', ' ').capitalize()}](figures/{name})", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis" / "RESULTS.md")
    args = parser.parse_args()
    root = args.root
    phases = {p: read(root / "analysis" / f"{p}_summary.json")
              for p in ("val", "test") if (root / "analysis" / f"{p}_summary.json").is_file()}
    text = [
        "# Cube lift proposal results", "",
        "[Protocol](PROTOCOL.md) · [Reproduction](REPRODUCE.md) · [Prior planning theory](../action_ranking/THEORY.md)", "",
        "We tested whether preserving useful grasp-and-lift proposals lets a frozen model exploit its learned representation. "
        "The controller kept the ordinary latent cost and the 160 by 8 CEM budget. Only routed goals received intact training "
        "snippets in the first four rounds. Task labels informed the fit-side visual estimator and training-only support library. "
        "The controller received start and goal images at inference. CUDA and EGL used physical GPU 0.", "",
    ]
    gate = root / "development_decision.json"
    if gate.is_file():
        obj = read(gate)
        status = "advanced to the held-out comparison" if obj["advance"] else "stopped at the development rule"
        text.extend([f"The frozen rule **{status}**.", ""])
        text.extend([f"- {reason}." for reason in obj["failures"]])
    elif "val" in phases:
        text.extend(["The development control comparison finished. The first-solve terminal-coverage audit determines whether confirmation can start.", ""])
    for phase, summary in phases.items():
        text.extend([phase_report(root, phase, summary), ""])
    text += [
        "## Theoretical interpretation", "",
        "For squared terminal position error, the difference between the returned plans equals the change in the "
        "best available physical error plus the change in decision regret. The best available error uses a bank "
        "that includes the returned mean. The terminal coverage criterion uses scored candidates only. A favorable "
        "proposal distribution can improve the attainable error. A high-regret latent choice or the final averaging "
        "operation can consume that improvement. The achieved downstream effect is measured at the 4 cm first hit "
        "over 50 executed actions, with replanning after each five-command prefix.", "",
        "The lower-target coupling holds on episodes routed to standard CEM. Under identical commands and identical grading "
        "the success difference there equals zero. On routed lower goals the loss can be at most one per goal. Therefore "
        "the lower false-activation probability bounds the population success loss under the stated sampling and coupling "
        "assumptions.", "",
        "The PEIRA curvature calculation applies to a realizable independent missing direction under its stated moment "
        "conditions. The Cube proposal intervention varies search in frozen checkpoints. The late-H1 and shuffled-H1 "
        "interaction with search tests differential planner utility. Stronger claims about temporal correspondence, "
        "nonstationary dynamics, or recovery from visual information loss require their own experimental evidence.", "",
    ]
    args.output.write_text("\n".join(text))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
