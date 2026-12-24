"""Paired continuations using the frozen Cube optimizer, schedule, sampling and exports."""

import sys, hashlib, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from experiments.cube.train import (
    Training,
    Bank,
    owner,
    verify,
    read,
    digest,
    freeze,
    atomic_torch,
    atomic_json,
    audit_export,
)
from .match import assignments, fingerprint, ROOT, OLD, K, STEPS, SEEDS


def repack(z, i, j):
    # Map the seven original row pairs into two-frame samples. This affects H1 only.
    p = torch.as_tensor(
        np.stack([8 * (i // 7) + i % 7, 8 * (j // 7) + j % 7 + 1], 1), device=z.device
    )
    return z.flatten(0, 1)[p]


def build_pairs(order, seed):
    data = []
    h = hashlib.sha256()
    for _, i, j in assignments(order, seed):
        fingerprint(h, i, j)
        data.append((i, j))
    assert h.hexdigest() == read(ROOT / "support.json")["seeds"][str(seed)]["sha"]
    return data


def bind(t, mode, data):
    def pre(module, args):
        i, j = data[t.i - t.k]
        return (repack(args[0], i, i if mode == "L" else j),)

    return t.peira.register_forward_pre_hook(pre)


def execute(b, seed, mode, data, gpu):
    d = ROOT / f"{seed}_{mode}"
    d.mkdir(exist_ok=True)
    ref = read(ROOT / "support.json")["seeds"][str(seed)]
    cfg = digest(ROOT / "design.json")
    if (d / "complete.json").exists():
        rec = read(d / "complete.json")
        assert rec["design"] == cfg and digest(d / "p100.pt") == rec["weights"]
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = Training(
        b, seed, "L"
    )  # original constructor checks shared initialization, order and contract
    t.d = d
    freeze(d / "contract.json", dict(t.contract, correspondence=mode, design=cfg))
    assert ref["order"] == t.init["order"]
    parent = OLD / f"{seed}_A/parent.pt"
    assert digest(parent) == ref["parent"]
    t.restore(parent, True)
    assert read(d / "fork.json") == read(OLD / f"{seed}_L/fork.json")
    tick = time.monotonic()
    bind(t, mode, data)
    # Persist only a single transient restart per GPU, rather than a copy at each snapshot.
    t.contract.update(correspondence=mode, design=cfg)
    restart = ROOT / f"resume{gpu}.pt"
    if restart.exists():
        st = torch.load(restart, map_location="cpu", weights_only=False)
        if st["contract"] == t.contract:
            t.restore(restart)
        del st
    with ThreadPoolExecutor(max_workers=1) as pool:
        f = pool.submit(b.images, t.order[t.i])
        while t.i < STEPS:
            im = f.result()
            if t.i + 1 < STEPS:
                f = pool.submit(b.images, t.order[t.i + 1])
            row = t.step(im)
            if t.i == K + 1:
                base = read(OLD / f"{seed}_A/logs.json")[K]
                assert all(row[x] == base[x] for x in ("pred", "svreg", "lr"))
                assert row["mh_peira_eta"] == 1.0
            if t.i % 250 == 0 or t.i == STEPS:
                t.elapsed += time.monotonic() - tick
                if t.i < STEPS:
                    # Save via the original atomic writer with a device-specific path.
                    t.save(restart.resolve())
                print(time.ctime(), d.name, t.i, round(t.elapsed, 1), flush=True)
                tick = time.monotonic()
    assert len(t.logs) == K and all(x["active"] for x in t.logs)
    assert sum(int(x["pairs_h1"]) for x in t.logs) == ref["used"]
    atomic_torch(d / "p100.pt", t.model.state_dict())
    atomic_json(d / "logs.json", t.logs)
    audit_export(t)
    freeze(
        d / "complete.json",
        dict(
            receipt=verify(gpu),
            design=cfg,
            seconds=t.elapsed,
            peak=torch.cuda.max_memory_allocated() / 2**20,
            weights=digest(d / "p100.pt"),
            logs=digest(d / "logs.json"),
            fork=digest(d / "fork.json"),
        ),
    )


def main(gpu):
    verify(gpu)
    torch.use_deterministic_algorithms(True)
    for k, sha in read(ROOT / "design.json")["files"].items():
        assert digest(k) == sha, k
    b = Bank()
    for seed in SEEDS:
        if owner(seed) != gpu:
            continue
        order = (
            np.random.default_rng(seed)
            .permutation(b.starts)[: STEPS * 256]
            .reshape(STEPS, 256)
        )
        data = build_pairs(order, seed)
        for mode in ("LC" if (seed // 2) % 2 == 0 else "CL"):
            execute(b, seed, mode, data, gpu)


if __name__ == "__main__":
    main(int(sys.argv[1]))
