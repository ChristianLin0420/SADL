"""Reuse the frozen trainer, comparing records with undefined distance correlations."""

import json
import math
import torch
from unittest.mock import patch
from experiments.pusht import run
from .device import owner, verify
import sys
from .train import Final, Bank
from .design import (
    ARMS,
    KEYS,
    OUT,
    SEEDS,
    read,
    freeze,
    digest,
    sources,
    training_state,
)


def comparable(rows):
    result = []
    for row in rows:
        v = dict(row)
        for name in ("block_rho", "agent_rho"):
            if math.isnan(v[name]):
                v[name] = None
        result.append(v)
    return json.dumps(result, sort_keys=True, allow_nan=False)


def main(device):
    verify(device)
    assert read(OUT / "freeze.json")["sources"] == sources()
    bank = Bank()
    finals = {}
    for arm in ARMS:
        if arm == "M":
            bank.motion = training_state(bank)
        for seed in SEEDS:
            if owner(seed) != device:
                continue
            key = f"{seed}_{arm}"
            folder = OUT / key
            if not (folder / "complete.json").exists():
                print("starting", key, flush=True)
                r = Final(bank, seed, arm)
                with patch.object(run, "gpu", lambda: verify(device)):
                    r.execute()
                del r
                torch.cuda.empty_cache()
            done = read(folder / "complete.json")
            state = torch.load(
                folder / "last.pt", map_location="cpu", weights_only=False
            )
            curve = read(folder / "curve.json")
            assert comparable(state["curve"]) == comparable(curve) and state[
                "contract"
            ]["replication"] == digest(OUT / "freeze.json")
            assert (
                state["step"] == done["steps"] == 5017
                and done["gpu"]["physical_gpu"] == device
                and done["export_drift"] <= 1e-5
            )
            assert done["checkpoint"] == digest(folder / "last.pt")
            assert [r["pct"] for r in curve] == list(range(0, 101, 5))
            active = 0 if state["peira"] is None else int(state["peira"]["step"])
            assert active == (0 if arm == "A" else 2509)
            assert sum("energy" in v for v in state["logs"]) == active
            finals[key] = dict(
                sha=done["checkpoint"],
                curve=digest(folder / "curve.json"),
                weights=digest(folder / "exports/pusht/weights_epoch_1.pt"),
                active=active,
                order=state["contract"]["order"],
            )
            assert comparable(curve[:1]) == comparable(
                read(OUT / f"{seed}_A/curve.json")[:1]
            )
            assert state["contract"]["order"] == finals[f"{seed}_A"]["order"]
            del state
            print("complete", key, flush=True)
    assert set(finals) == {k for k in KEYS if owner(int(k[:4])) == device}
    freeze(OUT / f"gpu{device}.json", finals)


if __name__ == "__main__":
    main(int(sys.argv[1]))
