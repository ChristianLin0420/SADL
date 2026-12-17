"""Check independently executed fallback commands and grading."""

import sys

import numpy as np

from experiments.pusht.design import freeze
from .design import ROOT


def main(phase, key):
    replay = ROOT / f"{phase}_fallback_{key}_matched/trial.npz"
    if phase == "val" and not replay.exists():
        replay = ROOT / f"fallback_{key}_matched/trial.npz"
    with np.load(ROOT / f"{phase}_{key}_base/trial.npz") as base, np.load(
        replay
    ) as repeat, np.load(ROOT / f"{phase}_{key}_matched/trial.npz") as routed:
        route = base["route"]
        assert np.array_equal(repeat["tasks"], base["tasks"])
        assert np.array_equal(repeat["route"], route)
        assert np.array_equal(routed["route"], route)
        error = 0.
        for target, take in ((base, ~route), (routed, route)):
            for field in ("command", "contact", "work", "hit_time"):
                assert np.array_equal(target[field][take], repeat[field][take], equal_nan=True), field
            np.testing.assert_allclose(repeat["tr"][take], target["tr"][take], atol=1e-8, rtol=0.)
            if take.any():
                error = max(error, float(np.nanmax(np.abs(repeat["tr"][take] - target["tr"][take]))))
        result = dict(phase=phase, key=key, fallback=int((~route).sum()), independently_rerun=int(len(route)),
                      maximum_coordinate_delta_m=error, exact_commands=True, exact_success_and_timing=True)
        freeze(ROOT / f"fallback_{phase}_receipt.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
