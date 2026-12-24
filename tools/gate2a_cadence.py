"""Replay frozen CEM exports with exactly five primitive actions between plans."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from experiments.pusht.report import audit, SEEDS, ROOT, read, paired, atomic_json
from experiments.pusht.design import validate_rows, digest

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "src/model"


def replay(key):
    old = ROOT / key / "cem_seed42"
    work = ROOT / key / "primitive5"
    work.mkdir(exist_ok=True)
    side = work / "evaluation.txt.json"
    args = yaml.safe_load((old / "hydra/.hydra/overrides.yaml").read_text())
    args[args.index("plan_config.receding_horizon=5")] = (
        "plan_config.receding_horizon=1"
    )
    args[args.index(f"output.filename={old}/evaluation.txt")] = (
        f"output.filename={work}/evaluation.txt"
    )
    cmd = [
        sys.executable,
        str(REPO / "eval/protocol.py"),
        f"--config-path={MODEL}/config/eval",
        "--config-name=pusht",
        *args,
        f"hydra.run.dir={work}/hydra",
    ]
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("INVERSE_", "INTACT_"))
    }
    env.update(
        MUJOCO_EGL_DEVICE_ID="1",
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        STABLEWM_HOME=str(old / "cache"),
        WANDB_MODE="disabled",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        EVAL_SPEC=str(old / "spec.json"),
        PYTHONPATH=os.pathsep.join([str(MODEL), str(REPO / "src")]),
    )
    if (
        digest(old / "cache/checkpoints/model/weights_epoch_1.pt")
        != read(ROOT / "finals.json")[key]["weights"]
    ):
        raise ValueError("export mismatch")
    if not side.exists():
        with (work / "evaluation.log").open("w") as log:
            subprocess.run(
                cmd,
                cwd=MODEL,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    result = read(side)
    expected = dict(
        horizon=5,
        action_block=5,
        receding_horizon=1,
        eval_budget=50,
        goal_offset_steps=25,
        num_samples=300,
        n_steps=30,
        topk=30,
        solver_batch_size=1,
        actor_warmstart=False,
        seed=42,
        episode_split="test",
    )
    if (
        any(result[k] != v for k, v in expected.items())
        or result["gpu_receipt"]["physical_gpu"] != 1
    ):
        raise ValueError("cadence mismatch")
    trace = result["solver_trace"]
    if (
        trace["get_cost_calls"] <= 0
        or trace["candidate_sequences"] != 300 * trace["get_cost_calls"]
    ):
        raise ValueError("solver mismatch")
    rows = [
        dict(
            episode=r["episode"],
            start=r["start_step"],
            success=r["success"],
            xy_error=r["xy_error"],
            angle_error=r["angle_error"],
        )
        for r in result["episodes"]
    ]
    validate_rows(rows, read(ROOT / "data.json")["test"])
    print(key, sum(r["success"] for r in rows), result["eval_total_time"], flush=True)
    return dict(
        rows=rows,
        seconds=result["eval_total_time"],
        gpu=result["gpu_receipt"],
        trace=trace,
        config=expected,
        solves=result["metrics"]["solver_timing"]["num_solves"],
    )


def main():
    audit()
    data = {}
    for s in SEEDS:
        for a in "ABC":
            key = f"{s}_{a}"
            data[key] = replay(key)
            atomic_json(ROOT / "review/primitive5.json", data)
    values = {
        a: np.array(
            [[r["success"] for r in data[f"{s}_{a}"]["rows"]] for s in SEEDS], int
        )
        for a in "ABC"
    }
    comparisons = {}
    for a in "BC":
        diffs = values[a] - values["A"]
        comparisons[a] = dict(
            **paired(values[a], values["A"]),
            wins=int((diffs > 0).sum()),
            losses=int((diffs < 0).sum()),
            ties=int((diffs == 0).sum()),
        )
    atomic_json(ROOT / "review/primitive5_deltas.json", comparisons)


if __name__ == "__main__":
    main()
