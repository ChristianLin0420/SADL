"""Initialize every treatment from identical serialized weights, optimizer and RNG."""

import hashlib
import pickle
import sys
from unittest.mock import patch
import torch
import numpy as np
from experiments.pusht import run
from train_mixed import atomic_torch, restore_rng, rng_state
from .train import Final, Bank
from .design import (
    OUT,
    SEEDS,
    ARMS,
    KEYS,
    read,
    freeze,
    digest,
    sources,
    training_state,
)
from .device import owner, verify
from .resume import comparable


def hashes(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def rng_hash(rng):
    parts = [pickle.dumps(rng[k]) for k in ["numpy", "python"]] + [
        rng[k].cpu().numpy().tobytes() for k in ["torch", "cuda"]
    ]
    return hashlib.sha256(b"".join(parts)).hexdigest()


def start(r, device):
    p = OUT / f"init_{r.seed}.pt"
    if not p.exists():
        assert r.arm == "A"
        atomic_torch(
            p,
            dict(
                weights=r.model.state_dict(),
                opt=r.opt.state_dict(),
                rng=rng_state(),
                order=r.contract["order"],
                seed=r.seed,
                device=device,
            ),
        )
    x = torch.load(p, map_location="cpu", weights_only=False)
    assert (
        x["device"] == device
        and x["seed"] == r.seed
        and x["order"] == r.contract["order"]
    )
    r.model.load_state_dict(x["weights"], strict=True)
    r.opt.load_state_dict(x["opt"])
    assert (
        not r.opt.state and r.step == 0 and (r.peira is None or int(r.peira.step) == 0)
    )
    initial = hashes(r.model)
    assert all(
        torch.equal(v.detach().cpu(), x["weights"][k])
        for k, v in r.model.state_dict().items()
    )
    inputs = r.bank.batch(r.order[: r.batch])
    data = hashlib.sha256()
    for t in inputs:
        data.update(t.detach().cpu().numpy().tobytes())
    del inputs
    restore_rng(x["rng"])
    stamp = dict(
        seed=r.seed,
        device=device,
        artifact=digest(p),
        weights=initial,
        inputs=data.hexdigest(),
        order=x["order"],
        rng=rng_hash(rng_state()),
    )
    assert stamp["rng"] == rng_hash(x["rng"])
    freeze(r.path / "initial.json", stamp)
    assert stamp == read(OUT / f"{r.seed}_A" / "initial.json")
    restore_rng(x["rng"])


def main(device):
    verify(device)
    assert read(OUT / "freeze.json")["sources"] == sources()
    bank = Bank()
    bank.motion = training_state(bank)
    finals = {}
    for seed in SEEDS:
        if owner(seed) != device:
            continue
        for arm in ARMS:
            key = f"{seed}_{arm}"
            d = OUT / key
            if not (d / "complete.json").exists():
                print("starting", key, flush=True)
                r = Final(bank, seed, arm)
                start(r, device)
                with patch.object(run, "gpu", lambda: verify(device)):
                    r.execute()
                del r
                torch.cuda.empty_cache()
            init = read(d / "initial.json")
            assert init == read(OUT / f"{seed}_A" / "initial.json") and init[
                "artifact"
            ] == digest(OUT / f"init_{seed}.pt")
            done = read(d / "complete.json")
            state = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
            curve = read(d / "curve.json")
            assert comparable(state["curve"]) == comparable(curve)
            assert state["contract"]["replication"] == digest(OUT / "freeze.json")
            assert (
                state["step"] == done["steps"] == 5017
                and done["gpu"]["physical_gpu"] == device
            )
            assert done["export_drift"] <= 1e-5 and done["checkpoint"] == digest(
                d / "last.pt"
            )
            assert [v["pct"] for v in curve] == list(range(0, 101, 5))
            active = 0 if state["peira"] is None else int(state["peira"]["step"])
            assert (
                active == (0 if arm == "A" else 2509)
                and sum("energy" in v for v in state["logs"]) == active
            )
            assert state["contract"]["order"] == init["order"]
            first = {k: state["logs"][0][k] for k in ["pred", "svreg"]}
            assert np.isfinite(list(first.values())).all()
            finals[key] = dict(
                sha=done["checkpoint"],
                curve=digest(d / "curve.json"),
                weights=digest(d / "exports/pusht/weights_epoch_1.pt"),
                active=active,
                order=init["order"],
                initial=init,
                first=first,
            )
            print("complete", key, first, flush=True)
            del state
    assert set(finals) == {k for k in KEYS if owner(int(k[:4])) == device}
    freeze(OUT / f"gpu{device}.json", finals)


if __name__ == "__main__":
    main(int(sys.argv[1]))
