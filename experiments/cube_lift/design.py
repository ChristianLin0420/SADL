"""Freeze episode assignments and verify the inherited Cube artifacts."""

import argparse
import time
from pathlib import Path

import h5py
import numpy as np

from experiments.action_ranking.bank import CUBE, DEST, ROOT as RANKING
from experiments.cube.fetch import SHA
from experiments.pusht.design import digest, freeze, read

ROOT = Path("runs/cube_lift")
SEEDS = tuple(range(4300, 4312))
ARMS = "ALC"
TOL = 0.04
AUDIT_SLOTS = (0, 5, 10, 15)


def inventory():
    ROOT.mkdir(parents=True, exist_ok=True)
    old = read(RANKING / "design.json")
    splits = read(CUBE / "split.json")
    exclude = set(splits["plan"]) | {r["ep"] for r in old["tasks"]}
    exclude.update(splits["val"][:2])  # original Cube plumbing smoke episodes
    refs = {f"{seed}_{arm}": old["checkpoints"][f"{seed}_{arm}"] for seed in SEEDS for arm in ARMS}
    for ref in refs.values():
        p = Path(ref["path"])
        assert digest(p / "contract.json") == ref["contract"]
        assert digest(p / "p100.pt") == ref["weight"]
    with h5py.File(DEST, "r") as dataset:
        height = dataset["privileged_block_0_pos"][:].reshape(-1, 201, 3)[..., 2]
    delta = height[:, 25:] - height[:, :-25]
    rng = np.random.default_rng(601217)
    cases = []
    support = {}
    for name, n in (("val", 48), ("test", 160)):
        remaining = [int(ep) for ep in rng.permutation(splits[name]) if ep not in exclude]
        # Alternate direction so both strata draw from the same episode order.
        support[name] = {
            label: sum(bool(np.any(sign * delta[ep] > TOL)) for ep in remaining)
            for label, sign in (("lift", 1), ("lower", -1))
        }
        seen = set()
        for slot in range(n):
            for label, sign in (("lift", 1), ("lower", -1)):
                for ep in remaining:
                    if ep in seen:
                        continue
                    starts = np.flatnonzero(sign * delta[ep] > TOL)
                    if len(starts):
                        start = int(rng.choice(starts))
                        cases.append(dict(id=len(cases), split=name, direction=label, ep=ep,
                                          start=start, slot=slot,
                                          audit=name == "test" and label == "lift" and slot % 4 == 0))
                        seen.add(ep)
                        break
                else:
                    raise RuntimeError(f"Short {name} {label} support at slot {slot}. {support}")
    fit = rng.permutation(splits["fit"]).tolist()
    payload = dict(
        cases=cases, support=support, fit=fit[:400], calibration=fit[400:],
        checkpoints=refs, data_expected_sha=SHA, split_sha=digest(CUBE / "split.json"),
        excluded=sorted(exclude), audit_dev_later_slots=list(AUDIT_SLOTS),
    )
    freeze(ROOT / "design.json", payload)
    print("Unique goals", len({c["ep"] for c in cases}), support, flush=True)


def verify_dataset():
    start = time.monotonic()
    actual = digest(DEST)
    assert actual == SHA
    freeze(ROOT / "dataset_receipt.json", dict(sha256=actual, bytes=DEST.stat().st_size))
    print("Dataset verified in seconds", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["inventory", "verify_dataset"])
    globals()[parser.parse_args().task]()
