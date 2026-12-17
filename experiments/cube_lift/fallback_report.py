"""Write the archived audit report and insert the observed results in the paper."""

import argparse
import csv
import json
import re
from pathlib import Path

PAPER = Path("docs/mh_peira/paper")
EVIDENCE = PAPER / "evidence"
ORDER = {"A": "SVReg", "L": "Late H1", "C": "Shuffled H1"}


def read(name):
    return json.loads((EVIDENCE / name).read_text())


def traced_summary(receipt):
    n = len(receipt.get("lower_tasks", receipt["tasks"])) * len(receipt["results"])
    standard = sum(len(x["base1"]) for x in receipt["results"].values())
    matched = sum(len(x["matched"]) for x in receipt["results"].values())
    return n, standard, matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-manuscript", action="store_true")
    args = parser.parse_args()
    study = read("independent_summary.json")
    assert study["complete"] and study["comparisons"] == 5760
    prior_decision = study["original_confirmation_decision"]
    assert not prior_decision["fallback_exact"] and not prior_decision["recommend"]
    control = traced_summary(read("trace_receipt.json"))
    mixed = traced_summary(read("mixed_trace_receipt.json"))
    original = read("mixed_trace_receipt.json")
    divergences = [(policy, row) for checks in original["results"].values()
                   for policy, rows in checks.items() for row in rows]
    results = study["arms"]
    losses, wins, commands, hit_times = (
        sum(r[key] for r in results.values()) for key in ("losses", "wins", "command_diff", "timing_diff")
    )
    historical_commands = sum(r["original_command_diff"] for r in results.values())
    historical_times = sum(r["original_timing_diff"] for r in results.values())
    historical_losses = sum(r["original_losses"] for r in results.values())
    historical_wins = sum(r["original_wins"] for r in results.values())
    with (EVIDENCE / "independent_pairs.csv").open(newline="") as handle:
        archive_switches = [
            row for row in csv.DictReader(handle)
            if (int(row["hit_base"]) > 0) != (int(row["hit_original"]) > 0)
        ]
    assert len(archive_switches) == historical_losses + historical_wins
    upper = 100 * study["harmful_goal_upper_95"]
    agreement = (
        "First-hit timing and executed commands agreed in every fresh pair."
        if hit_times == commands == 0 else
        f"Among the fresh pairs, {hit_times} differed in first-hit timing and {commands} differed in executed commands."
    )

    text = f"""# Independent Cube lower-target replay

[Manuscript](MANUSCRIPT.md) · [Protocol](FALLBACK_PROTOCOL.md) · [Paired records](evidence/independent_pairs.csv) · [Full summary](evidence/independent_summary.json) · [Raw file manifest](evidence/independent_files.csv)

We independently executed {study['individual_executions']:,} policy episodes on GPU 0 with all 160 lower goals and 36 checkpoints from the original confirmation. Each outcome came from a new closed-loop simulation. Both policies used the original planner and fixed eight-task batches. This replication groups lower goals together, changing batch membership relative to the original mixed-direction evaluation. The router activated for zero lower goals. The same checkpoint and goal are paired under the two policies.

| Representation | Standard /1920 | Routed /1920 | Wins | Losses | First-hit discrepancies | Command discrepancies | One-sided lower 95% bound (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for arm, label in ORDER.items():
        row = results[arm]
        text += (
            f"| {label} | {row['base']} | {row['matched']} | {row['wins']} | {row['losses']} | "
            f"{row['timing_diff']} | {row['command_diff']} | {100 * row['success_effect']['lo_one_sided']:+.3f} |\n"
        )
    margin = ("All three one-sided crossed lower bounds cleared" if study["above_margin"]
              else "At least one one-sided crossed lower bound fell at or below")
    text += f"""
Across {study['comparisons']:,} pairs, we observed {wins} wins and {losses} losses. {margin} the predeclared −3 percentage point benchmark. The resampling draws whole goals and seed families. When all paired binary outcomes agree, resampling from those cells yields an interval of zero width. It summarizes the observed table. A separate conservative sensitivity analysis counts any goal with a harmful result for at least one evaluated checkpoint. There were {study['harmful_goals']}/160 such goals. The exact upper limit is {upper:.2f}% given independent Bernoulli goal draws for this fixed collection of checkpoints and the paired execution protocol.

![Independent lower-target outcome and command comparisons](figures/fallback.png)

{agreement} The largest position difference was {1e6 * max(r['max_coordinate_delta_m'] for r in results.values()):.3f} μm. Comparing the newly executed standard policy against archived standard trials, {historical_commands} of {study['comparisons']:,} command traces and {historical_times} first-hit times differed. The fresh standard policy gained success on {historical_wins} pairs and lost success on {historical_losses}. This comparison combines independent numerical execution with different task-pack membership.
"""
    if archive_switches:
        text += "\n| Encoder | Seed | Goal | Archived best distance (cm) | Replay best distance (cm) |\n|---|---:|---:|---:|---:|\n"
        for row in archive_switches:
            text += (
                f"| {ORDER[row['arm']]} | {row['seed']} | {row['task']} | "
                f"{float(row['original_best_cm']):.5f} | {float(row['replay_base_best_cm']):.5f} |\n"
            )

    text += f"""
## Recorded stage comparisons

In the preselected lower-only packs, the first traced run and the independent standard repeat differed at a recorded stage for {control[1]}/{control[0]} pairs. The first standard run and the independent matched-policy run differed at a recorded stage for {control[2]}/{control[0]} pairs. In a targeted follow-up, we used the original mixed-direction task packs containing the six historic fallback discrepancies at late-H1 seed 4300. Across the {mixed[0]} lower goals in those packs, the corresponding counts were {mixed[1]} and {mixed[2]}. The process records SHA-256 hashes of full tensors rather than rounding numerical comparisons. Trace capture synchronizes some GPU operations, so these controls characterize the traced executions. The historic traces did not record every intermediate tensor.

"""
    if divergences:
        text += "| Mixed-pack comparison | Task | Replan index | First different recorded tensor |\n|---|---:|---:|---|\n"
        for mode, row in divergences:
            label = "Standard repeat" if mode == "base1" else "Matched policy"
            text += f"| {label} | {row['task']} | {row['replan']} | `{row['stage']}` |\n"
        text += "\n"
    else:
        text += "The mixed-pack controls did not reproduce the original fallback divergence at any recorded stage. The source of the original command differences remains unresolved.\n\n"
    text += f"""[Lower-only receipt](evidence/trace_receipt.json) · [Mixed-pack receipt](evidence/mixed_trace_receipt.json)

## Status of the original registration

The original coupled comparison had six command differences in 170 independently rerun fallback episodes, even though recorded first-hit behavior agreed. The bitwise condition failed. The follow-up measures outcome reliability under a repeated execution protocol on the same goal population and does not revise the original decision. The shared lift effect and the unsuccessful H1 interaction test retain their original uncertainty estimates.

The fresh main trials evaluated {study['scores']:,} live-task candidate scores. They took {study['sum_worker_s'] / 60:.1f} summed worker minutes, with overlap on GPU 0. CUDA UUID was `{study['cuda_uuid']}` and EGL used physical ordinal zero. [GPU and source receipts](evidence/RUN_RECEIPT.md).
"""
    (PAPER / "FALLBACK_RESULTS.md").write_text(text)
    if args.update_manuscript:
        manuscript = PAPER / "MANUSCRIPT.md"
        content = manuscript.read_text()
        if wins == losses == 0:
            rates = ", ".join(f"{100 * results[a]['base'] / results[a]['pairs']:.2f}%" for a in ORDER)
            outcome = (f"Both policies obtained the same success rates ({rates} for SVReg, late H1 and "
                       "shuffled H1). The crossed one-sided lower endpoints were zero on the observed pairs. ")
        else:
            changes = ", ".join(f"{100 * results[a]['success_effect']['difference']:+.2f}" for a in ORDER)
            outcome = (f"Paired lower-target changes were {changes} percentage points for SVReg, late H1 and "
                       "shuffled H1. ")
        audit = f"""<!-- AUDIT_RESULT_START -->
We then independently executed both policies on the 160 lower goals for all 36 checkpoints (11,520 executions). For both policies we grouped lower goals into eight-task batches. {outcome}{agreement} Across these goals, {study['harmful_goals']} had a harmful switch in any checkpoint. Under independent goal draws, the resulting {upper:.2f}% upper limit on goal-level harm applies to the evaluated checkpoint suite and execution protocol. The standard replay differed from the archived standard in {historical_commands:,} command traces and {historical_wins + historical_losses:,} binary outcomes. This sensitivity comparison combines a new run and changed batch composition. The original bitwise requirement remains unmet in the registered experiment. [Independent audit, uncertainty and traced controls](FALLBACK_RESULTS.md).

![Independent lower-target outcomes and command sensitivity](figures/fallback.png)

*Figure 6. Independent lower-goal replay. The dashed reference marks the −3 percentage point margin. The crossed intervals collapse at zero because outcomes agree in every sampled pair. The command comparison against the original run changes task-pack composition as well as execution.*
<!-- AUDIT_RESULT_END -->"""
        content, n = re.subn(r"<!-- AUDIT_RESULT -->|<!-- AUDIT_RESULT_START -->.*?<!-- AUDIT_RESULT_END -->",
                             lambda _: audit, content, flags=re.DOTALL)
        assert n == 1
        if wins == losses == 0:
            original_sentence = "The independent replay agreed on lower-target success in all 5,760 pairs. "
        else:
            original_sentence = (f"The independent lower-target replay had {wins} wins and {losses} losses "
                                 "across 5,760 pairs. ")
        abstract = re.compile(r"(?s)(## Abstract\n\n.*?)(The original replay reproduced first-hit outcomes while exposing command differences\.)")
        def update_abstract(match):
            prefix = re.sub(r"The independent (?:lower-target replay had .*?|replay agreed .*?)\. $", "", match[1])
            return prefix + original_sentence + match[2]
        content, n = abstract.subn(update_abstract, content, count=1)
        assert n == 1
        manuscript.write_text(content)


if __name__ == "__main__":
    main()
