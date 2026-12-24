"""Reuse the frozen trainer, comparing records with undefined distance correlations."""

import json
import math
import torch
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


def main():
    dev = read(OUT / "development.json")
    assert (
        dev["sources"] == sources()
        and dev["replay"]
        and dev["partition"] == digest(OUT / "partition.json")
    )
    freeze(
        OUT / "freeze.json",
        dict(
            sources=sources(),
            dev=digest(OUT / "development.json"),
            partition=digest(OUT / "partition.json"),
            ridges=digest(OUT / "ridges.json"),
            seeds=SEEDS,
            arms=ARMS,
            steps=5017,
            batch=256,
            active=2509,
            alpha=0.003,
            bootstrap=[24680, 10000],
        ),
    )
    bank = Bank()
    finals = {}
    for arm in ARMS:
        if arm == "M":
            bank.motion = training_state(bank)
        for seed in SEEDS:
            key = f"{seed}_{arm}"
            folder = OUT / key
            if not (folder / "complete.json").exists():
                print("starting", key, flush=True)
                r = Final(bank, seed, arm)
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
                and done["gpu"]["physical_gpu"] == 1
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
    assert set(finals) == set(KEYS)
    freeze(OUT / "finals.json", finals)


if __name__ == "__main__":
    main()
