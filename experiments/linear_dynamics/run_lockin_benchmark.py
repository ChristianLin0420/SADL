"""Pilot selection followed by the predeclared 400-run matrix on GPU 1."""
import argparse
import itertools
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import torch

from mh_peira_svreg.gpu_isolation import verify_gpu1
from .env import make_splits
from .runner import METHODS, source_digest, summarize, train_group, write_json


def cached_splits(root, seed):
    directory = root / "data"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"seed{seed}.pkl"
    if path.exists():
        try:
            with path.open("rb") as file:
                return pickle.load(file)
        except (EOFError, pickle.UnpicklingError):
            path.replace(path.with_suffix(f".corrupt.{time.time_ns()}"))
    data = make_splits(seed)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        pickle.dump(data, file, protocol=5)
    temporary.replace(path)
    write_json(directory / f"seed{seed}_audit.json", dict(calibration=data["calibration"], config=data["config"],
        splits={k: dict(source_seed=data[k]["source_seed"], episodes=len(data[k]["states"]), contact_rate=float(data[k]["contacts"].mean()), state_variance=data[k]["states"].var(axis=(0, 1)).tolist()) for k in ("train", "validation", "probe_fit", "test")}))
    return data


def run(root, pilot_steps=1000, main_steps=2000):
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "gpu_receipt.json", verify_gpu1())
    torch.set_num_threads(1)
    frozen = root / "frozen_config.json"
    if frozen.exists():
        selected = json.loads(frozen.read_text())
        if selected["main_steps"] != main_steps or selected["pilot_steps"] != pilot_steps:
            raise ValueError("frozen budgets differ; use a new output directory")
        if selected["source_digest"] != source_digest() or selected["pilot_table_sha256"] != hashlib.sha256((root / "pilot_table.json").read_bytes()).hexdigest():
            raise ValueError("frozen pilot provenance differs; use a new output directory")
    else:
        pilot_seeds = [1000, 1001]
        datasets = [cached_splits(root, s) for s in pilot_seeds]
        choices, pilot_table = {}, []
        for method in METHODS:
            candidates = []
            svweights = (.1, 1.) if method in ("svreg", "slow_svreg", "mh_peira_svreg") else (1.,)
            alphas = (.1, 1.) if method in ("peira", "mh_peira_svreg") else (1.,)
            for lr, svweight, alpha in itertools.product((.003, .01), svweights, alphas):
                config = dict(steps=pilot_steps, batch_size=64, lr=lr, svreg_weight=svweight, alpha=alpha, log_every=250)
                tag = f"lr{lr}_sv{svweight}_alpha{alpha}"
                rows = train_group(datasets, pilot_seeds, method, 4, "biased", config, root / "pilot" / method / tag)
                score = sum(min(r["validation"]["arm_r2"], r["validation"]["object_r2"]) for r in rows) / len(rows)
                candidate = dict(method=method, config=config, validation_score=score)
                candidates.append(candidate)
                pilot_table.append(candidate)
                write_json(root / "pilot_table.json", pilot_table)
                print(f"pilot {method} {tag}: validation balanced R2={score:.4f}", flush=True)
            best = sorted(candidates, key=lambda x: (-x["validation_score"], x["config"]["lr"], x["config"]["svreg_weight"], x["config"]["alpha"]))[0]
            choices[method] = dict(best["config"], steps=main_steps)
        selected = dict(pilot_seeds=pilot_seeds, main_seeds=list(range(20)), pilot_steps=pilot_steps, main_steps=main_steps,
                        configurations=choices, selection="maximum mean validation min(arm_R2,object_R2); ties lower lr, SVReg weight, alpha",
                        windows=17, predictor="two-layer tanh MLP, hidden=32", note="all final test statistics use last checkpoint")
        selected.update(source_digest=source_digest(), pilot_table_sha256=hashlib.sha256((root / "pilot_table.json").read_bytes()).hexdigest())
        write_json(frozen, selected)
        print("FROZEN CONFIGURATION", json.dumps(selected), flush=True)
    seeds = list(range(20))
    datasets = [cached_splits(root, s) for s in seeds]
    rows = []
    start = time.perf_counter()
    for k, init, method in itertools.product((4, 6), ("standard", "biased"), METHODS):
        directory = root / "main" / f"k{k}_{init}" / method
        result = train_group(datasets, seeds, method, k, init, selected["configurations"][method], directory)
        rows.extend(result)
        write_json(root / "core_results.json", rows)
        write_json(root / "core_summary.json", summarize(rows))
        print(f"main {len(rows)}/400 k={k} init={init} method={method}: objR2={sum(r['object_r2'] for r in result)/20:.4f} elapsed={time.perf_counter()-start:.1f}s", flush=True)
    summary = summarize(rows)
    matched = []
    for k, method in itertools.product((4, 6), ("svreg", "mh_peira_svreg")):
        matched.extend(train_group(datasets, seeds, method, k, "matched_standard", selected["configurations"][method], root / "matched_initialization" / f"k{k}" / method))
        write_json(root / "matched_initialization_results.json", matched)
        print(f"matched initialization {len(matched)}/80", flush=True)
    controls = [r for r in rows if r["method"] == "svreg" and r["initialization"] == "biased"]
    if not any(r["arm_selective_persistent_loss"] for r in controls):
        diagnostic = []
        for init, method in itertools.product(("standard", "biased"), METHODS):
            diagnostic.extend(train_group(datasets, seeds, method, 3, init, selected["configurations"][method], root / "diagnostic_k3" / init / method))
            write_json(root / "diagnostic_k3_results.json", diagnostic)
        write_json(root / "diagnostic_k3_summary.json", summarize(diagnostic))
    write_json(root / "CORE_COMPLETE.json", dict(core_runs=len(rows), failures=summary["failures"], steps=main_steps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/mh_peira"))
    parser.add_argument("--pilot-steps", type=int, default=1000)
    parser.add_argument("--main-steps", type=int, default=2000)
    args = parser.parse_args()
    if min(args.pilot_steps, args.main_steps) < 1:
        parser.error("step budgets must be positive")
    run(args.output.resolve(), args.pilot_steps, args.main_steps)


if __name__ == "__main__":
    main()
