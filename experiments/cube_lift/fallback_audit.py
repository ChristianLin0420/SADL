"""Independently execute both Cube policies on the frozen lower targets."""

import argparse
import hashlib
import os

import h5py
import numpy as np
import torch

from experiments.action_ranking.model import Frozen
from experiments.cube.data import env
from experiments.pusht.design import digest, freeze, read
from experiments.pusht_confirm.device import verify
from .control import PACK, prepare_cases, trial, verify_egl
from .design import ARMS, DEST, ROOT, SEEDS
from .router import Library, Router

OUTPUT = ROOT / "paper_fallback"
PHASE = str(OUTPUT.relative_to(ROOT)) + "/independent"


def array_hash(array):
    array = np.ascontiguousarray(array)
    sha = hashlib.sha256()
    sha.update(repr((array.shape, array.dtype.str)).encode("ascii"))
    sha.update(memoryview(array).cast("B"))
    return sha.hexdigest()


class Trace:
    """Record ordered hashes for each live task without retaining candidate banks."""

    def __init__(self):
        self.rows = {}

    def solve(self, step, ids, active, states, images, codes, goals, noises, rounds, plans):
        codes, goals, noises = [x.cpu().numpy() for x in (codes, goals, noises)]
        for j in np.flatnonzero(active):
            stages = dict(reset=states[j], image=images[j], code=codes[j],
                          goal_code=goals[j], noise=noises[:, j])
            for i, (candidate, score, elite) in enumerate(rounds):
                stages.update({
                    f"round_{i}_candidate": candidate[j], f"round_{i}_score": score[j],
                    f"round_{i}_elite": elite[j],
                })
            stages["returned_plan"] = plans[j]
            self.rows[f"{ids[j]}:{step}"] = {name: array_hash(x) for name, x in stages.items()}

    def execute(self, step, identifier, command, trajectory, state):
        self.rows[f"{identifier}:{step}"].update(
            executed_prefix=array_hash(command), position=array_hash(trajectory),
            end_state=array_hash(state),
        )


def comparison(reference, replay):
    differences = []
    for task in sorted({int(key.split(":")[0]) for key in reference | replay}):
        for step in range(10):
            key = f"{task}:{step}"
            a, b = reference.get(key), replay.get(key)
            if a is None and b is None:
                break
            if a is None or b is None:
                differences.append(dict(task=task, replan=step, stage="solve_presence"))
                break
            changed = [field for field in a if a[field] != b[field]]
            if changed:
                differences.append(dict(task=task, replan=step, stage=changed[0], changed=changed))
                break
    return differences


def traced_control(mixed=False):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.use_deterministic_algorithms(True)
    gpu = verify(0)
    gpu["egl_cuda_ordinal"] = verify_egl()
    design = read(ROOT / "design.json")
    candidates = [row for row in design["cases"]
                  if row["split"] == "test" and (mixed or row["direction"] == "lower")]
    implicated = (145, 147, 177, 213, 223, 253) if mixed else (145, 253)
    groups = {i // PACK for i, row in enumerate(candidates) if row["id"] in implicated}
    rows = [row for i, row in enumerate(candidates) if i // PACK in groups]
    assert len(rows) == (40 if mixed else 16)
    label = "mixed_control" if mixed else "control"
    router, library, sim = Router(), Library(), env()
    results = {}
    try:
        OUTPUT.mkdir(exist_ok=True)
        with h5py.File(DEST, "r") as ds:
            initial = prepare_cases(sim, rows, ds, router, label, OUTPUT / f"routing_{label}.npz")
        if not mixed:
            assert not initial[-1].any()
        lower = {r["id"] for r, route in zip(rows, initial[-1]) if r["direction"] == "lower" and not route}
        for arm in ("L" if mixed else ARMS):
            key = f"4300_{arm}"
            model = Frozen(key, design["checkpoints"][key])
            stages = {}
            for name, mode in (("base0", "base"), ("base1", "base"), ("matched", "matched")):
                trace = Trace()
                trace_prefix = "mixed_control_trace_" if mixed else "trace_"
                path = str(OUTPUT.relative_to(ROOT)) + "/" + trace_prefix + name
                trial(model, sim, rows, initial, router, library, mode, path, gpu,
                      reuse=False, observer=trace)
                stages[name] = trace.rows
            results[arm] = {
                name: [row for row in comparison(stages["base0"], stages[name]) if row["task"] in lower]
                for name in ("base1", "matched")
            }
            output = f"mixed_hashes_{key}.json" if mixed else f"hashes_{key}.json"
            freeze(OUTPUT / output, stages)
            del model
        receipt = "mixed_trace_receipt.json" if mixed else "trace_receipt.json"
        payload = dict(tasks=[r["id"] for r in rows], cuda=gpu["cuda_uuid"],
                       egl=gpu["egl_cuda_ordinal"], results=results)
        if mixed:
            payload["lower_tasks"] = sorted(lower)
        freeze(OUTPUT / receipt, payload)
    finally:
        sim.close()


def execute(keys):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.use_deterministic_algorithms(True)
    gpu = verify(0)
    gpu["egl_cuda_ordinal"] = verify_egl()
    design = read(ROOT / "design.json")
    assert read(ROOT / "development_decision.json")["advance"]
    rows = [row for row in design["cases"] if row["split"] == "test" and row["direction"] == "lower"]
    assert len(rows) == 160 and len({row["ep"] for row in rows}) == 160
    assert len(rows) % PACK == 0
    router, library, sim = Router(), Library(), env()
    try:
        OUTPUT.mkdir(exist_ok=True)
        with h5py.File(DEST, "r") as ds:
            initial = prepare_cases(sim, rows, ds, router, PHASE,
                                    OUTPUT / f"routing_independent_{keys[0]}.npz")
        assert not initial[-1].any()
        print("Frozen design", digest(ROOT / "design.json"), flush=True)
        for key in keys:
            print("Checkpoint", key, flush=True)
            model = Frozen(key, design["checkpoints"][key])
            # Alternate order to vary which policy sees the simulator first.
            modes = ("base", "matched") if int(key[:4]) % 2 == 0 else ("matched", "base")
            for mode in modes:
                dest = ROOT / f"{PHASE}_{key}_{mode}" / "trial.npz"
                if not dest.exists():
                    trial(model, sim, rows, initial, router, library, mode, PHASE, gpu, reuse=False)
            del model
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", nargs="+", default=[f"{s}_{a}" for a in ARMS for s in SEEDS])
    trace_mode = parser.add_mutually_exclusive_group()
    trace_mode.add_argument("--trace", action="store_true")
    trace_mode.add_argument("--trace-mixed", action="store_true")
    args = parser.parse_args()
    if args.trace or args.trace_mixed:
        traced_control(mixed=args.trace_mixed)
    else:
        execute(args.keys)
