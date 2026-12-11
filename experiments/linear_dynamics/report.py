"""Generate review tables and figures from recorded per-seed artifacts."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .runner import METHODS, summarize, write_json

COLORS = {"sg": "#A6ACB2", "svreg": "#20242A", "slow_svreg": "#787E85", "slow_svreg_gate1": "#4B5158", "peira": "#6E8FA8", "mh_peira_svreg": "#3A6183"}
NAMES = {"sg": "SG", "svreg": "SVReg", "slow_svreg": "Slow SVReg (0.1)", "slow_svreg_gate1": "Slow SVReg (1.0)", "peira": "PEIRA h=1", "mh_peira_svreg": "MH-PEIRA+SVReg"}


def save(fig, path, footnote):
    fig.text(.01, .015, footnote, fontsize=8, color="#5F656B")
    fig.tight_layout(rect=(0, .055, 1, .98))
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.2, zorder=1)
    ax.tick_params(labelsize=9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/mh_peira"))
    args = parser.parse_args()
    root = args.output.resolve()
    output = root / "summary"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": "#14171A", "svg.fonttype": "none"})
    rows = json.loads((root / "core_results.json").read_text())
    summary = summarize(rows)
    frozen = json.loads((root / "frozen_config.json").read_text())
    with (output / "core_per_seed.csv").open("w") as file:
        keys = ("seed", "method", "latent_dim", "initialization", "object_r2", "arm_r2", "jaggedness", "effective_rank", "recovery_step", "training_step_ms", "peak_memory_mib", "status")
        writer = csv.DictWriter(file, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (k, init) in zip(axes.flat, ((4, "standard"), (4, "biased"), (6, "standard"), (6, "biased"))):
        style(ax)
        for method in METHODS:
            history = [json.loads(line) for line in (root / "main" / f"k{k}_{init}" / method / "metrics.jsonl").read_text().splitlines()]
            steps = sorted({r["step"] for r in history})
            means, spread = [], []
            for step in steps:
                # Last record per seed handles interrupted/resumed snapshot repetition.
                values = {r["seed"]: r["object_r2"] for r in history if r["step"] == step}
                means.append(np.mean(list(values.values())))
                spread.append(np.std(list(values.values()), ddof=1))
            mean, sd = np.array(means), np.array(spread)
            ax.fill_between(steps, mean - sd, mean + sd, color=COLORS[method], alpha=.12, zorder=0)
            ax.plot(steps, mean, color=COLORS[method], linewidth=1.8 if method == "mh_peira_svreg" else 1.3)
            ax.scatter([steps[-1]], [mean[-1]], color=COLORS[method], s=12, marker="s")
        ax.axhline(.7, color="#8A9096", linestyle="--", linewidth=.8)
        ax.text(0, .71, "retention threshold 0.70", fontsize=8, color="#5F656B")
        ax.set(title=f"k={k}, {init} initialization", xlabel="Optimizer updates", ylabel="Held-out object R²")
    # A shared caption key avoids overlapping end labels in four dense panels.
    fig.text(.5, .965, "   |   ".join(NAMES[m] for m in METHODS), ha="center", fontsize=8)
    save(fig, output / "object_recovery", f"20 seeds per method/condition · mean ±1 SD · L20Y GPU 1 · 17-frame windows · {frozen['main_steps']} updates · frozen pilot selection")

    fig, ax = plt.subplots(figsize=(9, 4))
    style(ax)
    paired = summary["paired_object_improvement"]
    means = np.array([r["mean"] for r in paired])
    low = np.array([r["ci95"][0] for r in paired])
    high = np.array([r["ci95"][1] for r in paired])
    ax.errorbar(range(len(paired)), means, yerr=np.stack([means - low, high - means]), fmt="s", color=COLORS["mh_peira_svreg"], capsize=4)
    ax.axhline(0, color="#8A9096", linewidth=.8)
    ax.set_xticks(range(len(paired)), [f"k={r['latent_dim']} {r['initialization']}" for r in paired])
    ax.set(ylabel="Object R² difference: MH − SVReg", xlabel="Matched-seed comparison")
    save(fig, output / "paired_improvement", "20 paired seeds · 10,000 paired bootstrap resamples · 95% interval · all final test scores use the last checkpoint")

    frequency = json.loads((root / "frequency_results.json").read_text())
    fig, ax = plt.subplots(figsize=(11, 5))
    style(ax)
    frequency_flags = []
    for method in COLORS:
        subset = [r for r in frequency if r["method"] == method]
        omega = sorted({r["omega"] for r in subset})
        values = [np.array([r["signal_r2"] for r in subset if r["omega"] == w]) for w in omega]
        mean, sd = np.array([v.mean() for v in values]), np.array([v.std(ddof=1) for v in values])
        ax.fill_between(omega, mean - sd, mean + sd, color=COLORS[method], alpha=.12)
        ax.plot(omega, mean, color=COLORS[method], label=NAMES[method])
    ax.axhline(0, color="#8A9096", linewidth=.8)
    ax.set(xlabel="Rotation frequency (radians / frame)", ylabel="Held-out circle-state R²")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    save(fig, output / "frequency_recovery", "8 seeds · mean ±1 SD · 250-frame training trajectory · observation noise σ=0.3 · contact-pilot hyperparameters reused without frequency tuning")

    controls = json.loads((root / "population_curvature.json").read_text())
    curvature = json.loads((root / "contact_curvature.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k in zip(axes, (4, 6)):
        style(ax)
        for i, method in enumerate(("svreg", "peira_only", "joint")):
            selected = [r for r in curvature if r["latent_dim"] == k and r["objective"] == method]
            x = i + np.linspace(-.12, .12, len(selected))
            ax.scatter(x, [r["object_hessian_min"] for r in selected], s=14, color="#3A6183" if method == "joint" else "#787E85")
        ax.axhline(0, color="#8A9096", linewidth=.8)
        ax.set_xticks([0, 1, 2], ["SVReg joint", "PEIRA energy", "MH joint"])
        ax.set(title=f"Contact candidates, k={k}", ylabel="Minimum object-direction Hessian eigenvalue")
    save(fig, output / "contact_curvature", "20 seeds · FP64 direct-energy Hessian · fixed SVReg directions · negative curvature is a saddle only when full gradient norm <1e−6")

    locked = [g for g in summary["groups"] if g["method"] == "svreg" and g["initialization"] == "biased" and g["retention_rate"] < .95]
    improvement = [r for r in paired if r["initialization"] == "biased" and r["ci95"][0] > 0 and any(g["latent_dim"] == r["latent_dim"] for g in locked)]
    joint_saddles = [r for r in curvature if r["objective"] == "joint" and r["strict_saddle_evidence"]]
    high_frequency_deltas = []
    for omega in sorted({r["omega"] for r in frequency if r["omega"] >= .5}):
        baseline = np.mean([r["signal_r2"] for r in frequency if r["omega"] == omega and r["method"] == "svreg"])
        treatment = np.mean([r["signal_r2"] for r in frequency if r["omega"] == omega and r["method"] == "mh_peira_svreg"])
        high_frequency_deltas.append(float(treatment - baseline))
    decision = dict(core_runs=len(rows), expected_core_runs=400, frequency_runs=len(frequency), expected_frequency_runs=384,
                    baseline_lockin_reproduced=bool(locked), paired_improvement_supported=bool(improvement),
                    stationary_joint_contact_saddles=len(joint_saddles), high_frequency_deltas=high_frequency_deltas,
                    high_frequency_tradeoff=any(d < -.05 for d in high_frequency_deltas),
                    recommendation="GO to visual pilot review" if len(rows) == 400 and len(frequency) == 384 and locked and improvement and joint_saddles and not any(d < -.05 for d in high_frequency_deltas) else "NO-GO for the full hypothesis; review failure modes before visual training")
    write_json(output / "decision.json", decision)
    write_json(output / "statistics.json", summary)
    lines = ["# MH-PEIRA-SVReg: Gates 0–1 evidence", "", f"**{decision['recommendation']}**", "",
             "## Frozen protocol", "", f"Core: {len(rows)}/400 runs, seeds 0–19, k=4/6, standard and biased initialization. Pilot seeds: 1000/1001. {frozen['main_steps']} Adam updates, batch 64, 17 frames. No visual datasets or visual training.", "",
             "All methods use the same linear encoder and two-layer tanh action predictor, except Slow SVReg's documented gated residual and slow channel. Initializations and training samples match across methods. Main statistics use final checkpoints. No test scores selected hyperparameters.", "",
             "## Main benchmark", "", "| k | Initialization | Method | Object R² mean ± SD | Retained | Arm R² |", "|---:|---|---|---:|---:|---:|"]
    for g in summary["groups"]:
        lines.append(f"| {g['latent_dim']} | {g['initialization']} | {NAMES[g['method']]} | {g['object_r2_mean']:.3f} ± {g['object_r2_sd']:.3f} | {g['retention_rate']:.0%} | {g['arm_r2_mean']:.3f} |")
    lines += ["", "## Paired object recovery", "", "MH minus SVReg, matched seeds; 95% paired bootstrap intervals:", ""]
    for r in paired:
        lines.append(f"- k={r['latent_dim']} {r['initialization']}: {r['mean']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}].")
    lines += ["", "## Curvature", "", "Independent scalar competition is an analytically constructed positive control with unit variances; it differs from contact dynamics. Its stationary-point results:", ""]
    for r in controls:
        lines.append(f"- {r['objective']}: gradient norm {r['gradient_norm']:.2e}, object curvature {r['object_hessian_min']:+.4f}, finite even difference {r['finite_even_difference']:+.2e}.")
    lines += ["", f"Contact analysis: {len(curvature)} arm-constrained candidates with a linear predictor, including {sum(r['stationary'] for r in curvature)} passing full-gradient stationarity and {len(joint_saddles)} stationary joint-objective saddles. Nonstationary negative-curvature candidates do not establish strict saddles. These are separate diagnostics, not Hessians of the main nonlinear-predictor checkpoints.", "",
              "## Frequency and limitations", "", f"Circle sweep: {len(frequency)}/384 runs, eight seeds, frequencies 0.05–1.0 rad/frame, noise σ=0.3. Maximum observed high-frequency disadvantage versus SVReg: {min(high_frequency_deltas):+.3f} R². A shared temporal encoder sees signed lag correlation, so longer horizons need not preserve oscillatory signals.", "",
              "The bootstrap intervals describe this synthetic protocol and are not adjusted for multiple comparisons. A negative or null result is retained. Full landscape guarantees, nonlinear visual encoders, action augmentation, and label-free quality calibration remain unestablished.", "",
              "## Artifacts", "", "- core_per_seed.csv and statistics.json", "- object_recovery.png / .svg; paired_improvement.png / .svg", "- frequency_recovery.png / .svg; contact_curvature.png / .svg", "- decision.json; frozen_config.json in the parent directory", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
