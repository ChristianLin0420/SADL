"""Launch the same release CEM planner on a fixed episode manifest."""

import subprocess
import sys


from .data import DATA, ROOT
from .design import read, validate_rows


def evaluate(path, smoke=False):
    split = "train" if smoke else "test"
    data = read(ROOT / "data.json")
    tasks = data[split]
    ckpt = path / "exports/pusht"
    summary = path / "cem.json"
    side = path / "cem_seed42/evaluation.txt.json"
    command = [
        sys.executable,
        "evaluate.py",
        "--checkpoint",
        str(ckpt),
        "--task",
        "pusht",
        "--planner",
        "cem",
        "--data-dir",
        str(DATA.parent),
        "--seeds",
        "42",
        "--episodes",
        str(len(tasks)),
        "--gpu",
        "1",
        "--pilot-manifest",
        str(ROOT / "episodes.json"),
        "--split",
        split,
        "--output",
        str(summary),
    ]
    if not summary.exists():
        subprocess.run(command, check=True)
    obj = read(side)
    trace = obj["solver_trace"]
    solver = obj["solver_resolved"]
    if (
        obj["gpu_receipt"]["physical_gpu"] != 1
        or obj["episode_split"] != split
        or obj["actor_warmstart"]
        or obj["seed"] != 42
        or trace["get_cost_calls"] <= 0
        or trace["candidate_sequences"] != 300 * trace["get_cost_calls"]
        or [solver[k] for k in ("batch_size", "num_samples", "n_steps", "topk")]
        != [1, 300, 30, 30]
    ):
        raise RuntimeError("planner mismatch")
    rows = [
        dict(
            episode=r["episode"],
            start=r["start_step"],
            success=r["success"],
            xy_error=r["xy_error"],
            angle_error=r["angle_error"],
        )
        for r in obj["episodes"]
    ]
    validate_rows(rows, tasks)
    return dict(
        rows=rows, trace=trace, seconds=obj["eval_total_time"], gpu=obj["gpu_receipt"]
    )
