"""Presentation-only finalization; leaves frozen training sources unchanged."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.linear_dynamics.report import COLORS, NAMES
from experiments.linear_dynamics.runner import METHODS, write_json


def endpoint_labels(ax, endpoints, xmax):
    ordered = sorted(endpoints, key=lambda item: item[1])
    previous = -float("inf")
    for method, value in ordered:
        label_y = max(value, previous + .045)
        ax.annotate(f"{NAMES[method]}  {value:.3f}", xy=(xmax, value), xytext=(xmax * 1.06, label_y),
                    fontsize=8, color=COLORS[method], va="center",
                    arrowprops=dict(arrowstyle="-", color=COLORS[method], lw=.6))
        previous = label_y
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, max(hi, previous + .05))
    ax.set_xlim(-xmax * .03, xmax * 1.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.2)
    ax.tick_params(labelsize=9)


def save(fig, path, note):
    fig.text(.015, .015, note, fontsize=8, color="#5F656B")
    fig.tight_layout(rect=(0, .055, 1, 1))
    for suffix in (".png", ".svg"):
        fig.savefig(path.with_suffix(suffix), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/mh_peira"))
    args = parser.parse_args()
    root, output = args.root, args.root / "summary"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (k, init) in zip(axes.flat, ((4, "standard"), (4, "biased"), (6, "standard"), (6, "biased"))):
        endpoints = []
        for method in METHODS:
            history = [json.loads(line) for line in (root / "main" / f"k{k}_{init}" / method / "metrics.jsonl").read_text().splitlines()]
            steps = sorted({row["step"] for row in history})
            scores = [{row["seed"]: row["object_r2"] for row in history if row["step"] == step} for step in steps]
            means = np.array([np.mean(list(v.values())) for v in scores])
            sd = np.array([np.std(list(v.values()), ddof=1) for v in scores])
            ax.fill_between(steps, means-sd, means+sd, color=COLORS[method], alpha=.12)
            ax.plot(steps, means, color=COLORS[method], lw=1.8 if method=="mh_peira_svreg" else 1.3)
            ax.scatter([steps[-1]], [means[-1]], color=COLORS[method], marker="s", s=12)
            endpoints.append((method, means[-1]))
        ax.axhline(.7, color="#8A9096", ls="--", lw=.8)
        ax.text(0, .71, "retention threshold 0.70", fontsize=8, color="#5F656B")
        ax.set(title=f"k={k}, {init}", xlabel="Optimizer updates", ylabel="Held-out object R²")
        endpoint_labels(ax, endpoints, steps[-1])
        ax.set_xticks([0, 500, 1000, 1500, 2000])
    save(fig, output / "object_recovery", "20 seeds · mean ±1 SD · L20Y GPU 1 · 17-frame windows · 2,000 updates · final test scores · identical lines may overlap")

    frequency = json.loads((root / "frequency_results.json").read_text())
    fig, ax = plt.subplots(figsize=(11, 5))
    endpoints = []
    for method in COLORS:
        selected = [row for row in frequency if row["method"] == method]
        omega = sorted({row["omega"] for row in selected})
        values = [np.array([r["signal_r2"] for r in selected if r["omega"]==w]) for w in omega]
        means, sd = np.array([v.mean() for v in values]), np.array([v.std(ddof=1) for v in values])
        ax.fill_between(omega, means-sd, means+sd, color=COLORS[method], alpha=.12)
        ax.plot(omega, means, color=COLORS[method], lw=1.8 if method=="mh_peira_svreg" else 1.3)
        endpoints.append((method, means[-1]))
    ax.axhline(.5/(.5+.3**2), color="#8A9096", ls="--", lw=.8)
    ax.text(.05, .5/(.5+.3**2)+.005, "linear population oracle 0.847", color="#5F656B", fontsize=8)
    endpoint_labels(ax, endpoints, 1.)
    ax.set_xticks([.1,.2,.35,.5,.65,.8,1.])
    ax.set(xlabel="Rotation frequency (radians / frame)", ylabel="Held-out circle-state R²")
    save(fig, output / "frequency_recovery", "8 seeds · mean ±1 SD · 250-frame training trajectory · observation noise σ=0.3 · fixed contact-pilot hyperparameters")

    statistics = json.loads((output / "statistics.json").read_text())
    decision = json.loads((output / "decision.json").read_text())
    conditional = decision.pop("paired_improvement_supported", decision.get("improvement_in_confirmed_initialization_setting", False))
    decision["improvement_in_confirmed_initialization_setting"] = conditional
    decision["object_readout_improvement_supported"] = any(r["initialization"]=="biased" and r["ci95"][0]>0 for r in statistics["paired_object_improvement"])
    write_json(output / "decision.json", decision)
    report = output / "REPORT.md"
    text = report.read_text()
    deltas = decision["high_frequency_deltas"]
    text = text.replace(f"Maximum observed high-frequency disadvantage versus SVReg: {min(deltas):+.3f} R².", f"Mean high-frequency MH−SVReg differences range from {min(deltas):+.3f} to {max(deltas):+.3f} R².")
    marker = "\n## Additional review details\n"
    if marker in text:
        text = text.split(marker)[0]
    rows = json.loads((root / "core_results.json").read_text())
    extra = [marker, "Object-readout improvement versus SVReg is supported for the biased k=4/6 conditions. This is separate from evidence that a rank-matched initialization caused incumbent lock-in; both matched-control intervals touch zero. Single-horizon PEIRA and Slow SVReg also reach about 0.994 object R², so these runs do not establish a distinct multi-horizon advantage.", "", "The biased MH runs begin with readable object information and retain it. This study measures retention/prevention from biased starts; it does not demonstrate rescue after switching from a separately verified collapsed checkpoint.", "", "Trajectory jaggedness below is measured on held-out stochastic rollouts, not scripted smooth visual routes. It is descriptive and must not be equated with the visual paper's scripted-route score.", "", "| k | Init | Method | Jaggedness mean | Arm distance ρ mean | Effective rank mean |", "|---:|---|---|---:|---:|---:|"]
    for group in statistics["groups"]:
        selected = [r for r in rows if (r["latent_dim"],r["initialization"],r["method"])==(group["latent_dim"],group["initialization"],group["method"])]
        mean = lambda key: np.mean([r[key] for r in selected])
        extra.append(f"| {group['latent_dim']} | {group['initialization']} | {NAMES[group['method']]} | {mean('jaggedness'):.3f} | {mean('arm_distance_rho'):.3f} | {mean('effective_rank'):.3f} |")
    extra += ["", "The finalizer adds endpoint labels and clarifies decision-field names. It changes no scores, confidence intervals, thresholds, trained parameters, or frozen training source. Reproduce it after the report with `python tools/finalize_mh_evidence.py --root runs/mh_peira`.", ""]
    report.write_text(text + "\n".join(extra))


if __name__ == "__main__":
    main()
