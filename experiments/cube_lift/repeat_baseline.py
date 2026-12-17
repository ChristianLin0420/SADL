"""Repeat standard CEM on the whole task packs implicated in replay differences."""

import h5py
import numpy as np
import torch

from experiments.action_ranking.model import Frozen
from experiments.cube.data import env
from experiments.pusht.design import freeze, read
from experiments.pusht_confirm.device import verify
from .control import PACK, prepare_cases, trial, verify_egl
from .design import DEST, ROOT
from .router import Library, Router


def main():
    assert read(ROOT / "development_decision.json")["advance"]
    gpu = verify(0)
    gpu["egl_cuda_ordinal"] = verify_egl()
    torch.use_deterministic_algorithms(True)
    receipt = read(ROOT / "fallback_test_receipt.json")
    mismatches = {r["task"] for r in receipt["command_differences"] if r["fallback"]}
    design = read(ROOT / "design.json")
    rows = [r for r in design["cases"] if r["split"] == "test"]
    groups = {i // PACK for i, r in enumerate(rows) if r["id"] in mismatches}
    picks = [r for i, r in enumerate(rows) if i // PACK in groups]
    if not picks:
        print("No fallback command differences.")
        return
    assert len(picks) == PACK * len(groups) and len(rows) % PACK == 0
    model = Frozen(receipt["key"], design["checkpoints"][receipt["key"]])
    router, library, sim = Router(), Library(), env()
    phase = "repeat_test"
    with h5py.File(DEST, "r") as ds:
        initial = prepare_cases(sim, picks, ds, router, phase)
    trial(model, sim, picks, initial, router, library, "base", phase, gpu, reuse=False)
    with np.load(ROOT / f"test_{model.key}_base/trial.npz") as original, np.load(
        ROOT / f"{phase}_{model.key}_base/trial.npz"
    ) as repeated:
        ii = [int(np.flatnonzero(original["tasks"] == t).item()) for t in repeated["tasks"]]
        u, v = original["command"][ii], repeated["command"]
        diff = (~np.isclose(u, v, atol=0., rtol=0., equal_nan=True)).any(axis=(1, 2))
        err = float(np.nanmax(np.abs(repeated["tr"] - original["tr"][ii])))
        equality = np.array_equal(repeated["hit_time"], original["hit_time"][ii])
        result = dict(tasks=len(picks), identified_tasks=sorted(mismatches), same_hit_timing=bool(equality),
                      base_command_diff_tasks=repeated["tasks"][diff].tolist(), max_position_difference_m=err)
    freeze(ROOT / "standard_repeat_receipt.json", result)
    print(result, flush=True)
    sim.close()


if __name__ == "__main__":
    main()
