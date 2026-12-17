"""Matched closed-loop Cube evaluation of ordinary and selected scores."""

import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from experiments.cube.data import env
from experiments.pusht_confirm.device import verify
from experiments.pusht.design import digest, freeze, read
from .bank import (
    ROOT,
    DEST,
    SEEDS,
    advance,
    case_index,
    init_scene,
    restore,
    state,
    save_npz,
)
from .model import Frozen, encode, endpoint

CANDIDATES, ITERATIONS, ELITES = 160, 8, 16


@torch.inference_mode()
def cem(model, z, goal, noise, use, settings):
    n = len(z)
    mean = torch.zeros((n, 25, 5), device="cuda")
    scale = torch.ones_like(mean)
    choice = settings["choice"]
    a, b = settings["scales"][model.key]
    for eps in noise:
        cand = mean[:, None] + scale[:, None] * eps
        cand[:, 0] = mean
        raw = (cand * model.std + model.mean).clip(-1, 1)
        bounded = model.normalized(raw)
        vectors = endpoint(model.net, z, bounded)
        lat, xyz = model.scores(vectors, goal)
        cost = lat
        if use:
            cost = xyz if choice == "xyz" else 0.5 * (lat / a + xyz / b)
        idx = cost.topk(ELITES, largest=False).indices
        elite = cand[torch.arange(n, device="cuda")[:, None], idx]
        mean = elite.mean(1)
        scale = elite.std(1, correction=0).clamp_min(0.05)
    return (mean * model.std + model.mean).clip(-1, 1).cpu().numpy()


def noises(tasks, step):
    d = []
    for identifier in tasks:
        rng = np.random.default_rng(827000 + identifier * 17 + step)
        d.append(rng.standard_normal((ITERATIONS, CANDIDATES, 25, 5), dtype=np.float32))
    return torch.from_numpy(np.stack(d, axis=1)).cuda()


def rollout(model, sim, d, rows, settings, use, gpu):
    goals = []
    x = []
    z = []
    starts = []
    t0 = time.monotonic()
    for r in rows:
        goals.append(init_scene(sim, d, r))
        x.append(state(sim))
        idx = case_index(r)
        starts.append(d["privileged_block_0_pos"][idx])
        z.append(d["pixels"][idx + 25])
    image_goal = encode(model.net, np.stack(z))
    targets = np.array(goals)
    tr = np.full((len(rows), 50, 3), np.nan)
    cmd = np.full((len(rows), 50, 5), np.nan, dtype=np.float32)
    live = list(range(len(rows)))
    budgets = []
    solve_time = 0.0
    for s in range(10):
        budgets.append(len(live))
        if not live:
            break
        obs = []
        for j in live:
            restore(sim, x[j])
            obs.append(sim.render().copy())
        current = encode(model.net, np.stack(obs))
        hits = set()
        for begin in range(0, len(live), 8):
            ids = live[begin : begin + 8]
            noise = noises([rows[j]["id"] for j in ids], s)
            a = time.monotonic()
            next_cmd = cem(
                model,
                current[begin : begin + len(ids)],
                image_goal[ids],
                noise,
                use,
                settings,
            )
            solve_time += time.monotonic() - a
            for j, plan in zip(ids, next_cmd, strict=True):
                restore(sim, x[j])
                for k, raw in enumerate(plan[:5]):
                    point = advance(sim, raw)
                    tr[j, 5 * s + k] = point
                    cmd[j, 5 * s + k] = raw
                    if np.linalg.norm(point - targets[j]) <= 0.04:
                        hits.add(j)
                        break
                x[j] = state(sim)
        live = [j for j in live if j not in hits]
    path = ROOT / f"control_{model.key}_{int(use)}.npz"
    save_npz(
        path,
        tr=tr,
        command=cmd,
        start=starts,
        goal=targets,
        tasks=[r["id"] for r in rows],
        work=budgets,
        seconds=time.monotonic() - t0,
        solve_seconds=solve_time,
        gpu=gpu["physical_gpu"],
        uuid=gpu["cuda_uuid"],
        choice=settings["choice"] if use else "latent",
        selection_sha=digest(ROOT / "selection.json"),
    )
    print(
        path,
        len(rows) - len(live),
        "seconds",
        round(time.monotonic() - t0, 2),
        flush=True,
    )


def main():
    gpu = verify(0)
    torch.use_deterministic_algorithms(True)
    spec = read(ROOT / "design.json")
    settings = read(ROOT / "selection.json")
    rows = [r for r in spec["tasks"] if r["split"] == "test"]
    sim = env()
    with h5py.File(DEST, "r") as d:
        for seed in SEEDS:
            for arm in "AL":
                key = f"{seed}_{arm}"
                model = Frozen(key, spec["checkpoints"][key])
                model.fit(None)
                for use in (0, 1) if seed % 2 == 0 else (1, 0):
                    if not (ROOT / f"control_{key}_{use}.npz").exists():
                        rollout(model, sim, d, rows, settings, use, gpu)
                del model
    sim.close()


if __name__ == "__main__":
    main()
