"""Check independently executed fallback commands and grading."""

import sys

import numpy as np

from experiments.pusht.design import freeze, read
from .design import ROOT


def main(phase, key):
    replay = ROOT / f"{phase}_fallback_{key}_matched/trial.npz"
    if phase == "val" and not replay.exists():
        replay = ROOT / f"fallback_{key}_matched/trial.npz"
    directions = {r["id"]: r["direction"] for r in read(ROOT / "design.json")["cases"]}
    with np.load(ROOT / f"{phase}_{key}_base/trial.npz") as base, np.load(
        replay
    ) as repeat, np.load(ROOT / f"{phase}_{key}_matched/trial.npz") as routed:
        route = base["route"]
        assert np.array_equal(repeat["tasks"], base["tasks"])
        assert np.array_equal(repeat["route"], route)
        assert np.array_equal(routed["route"], route)
        error = 0.
        max_command = 0.
        different = []
        timing = True
        contact = True
        for target, take in ((base, ~route), (routed, route)):
            for field in ("work", "hit_time"):
                timing &= np.array_equal(target[field][take], repeat[field][take])
            contact &= np.array_equal(target["contact"][take], repeat["contact"][take])
            if take.any():
                distance = np.abs(repeat["tr"][take] - target["tr"][take])
                error = max(error, float(np.nanmax(distance)))
                a, b = repeat["command"][take], target["command"][take]
                mismatch = (~np.isclose(a, b, atol=0., rtol=0., equal_nan=True)).any(axis=(1, 2))
                max_command = max(max_command, float(np.nanmax(np.abs(a - b))))
                different.extend(dict(task=int(task), direction=directions[task], fallback=target is base)
                                 for task in repeat["tasks"][take][mismatch])
        result = dict(phase=phase, key=key, fallback=int((~route).sum()), independently_rerun=int(len(route)),
                      maximum_coordinate_delta_m=error, maximum_command_delta=max_command,
                      exact_commands=not different, command_differences=different,
                      exact_success_and_timing=timing, exact_contact_counts=contact)
        file = ROOT / f"fallback_{phase}_receipt.json"
        if phase == "val" and file.exists():
            file = ROOT / f"fallback_{phase}_detailed_receipt.json"
        freeze(file, result)
        print(result, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
