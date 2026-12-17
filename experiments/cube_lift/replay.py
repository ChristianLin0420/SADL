"""Replay actual scored candidates offline from their recorded simulator state."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np

from experiments.action_ranking.bank import advance, restore, save_npz
from experiments.cube.data import env
from experiments.pusht.design import digest, read
from .control import Contact, verify_egl
from .design import ROOT, TOL


def init():
    global SIM, CONTACT
    SIM = env()
    assert verify_egl() == 0
    CONTACT = Contact(SIM)


def simulate(scene, base, goal, commands):
    path = np.empty((len(commands), 25, 3), dtype=np.float64)
    pads = np.empty((len(commands), 25), dtype=np.uint8)
    tolerance = TOL ** 2
    for j, candidate in enumerate(commands):
        restore(SIM, scene)
        for k, command in enumerate(candidate):
            path[j, k] = advance(SIM, command)
            pads[j, k] = CONTACT.count()
    relative = path - goal
    d2 = np.einsum("ijk,ijk->ij", relative, relative)
    hit = d2 <= tolerance
    peak = path[..., 2].max(1)
    return dict(
        terminal=d2[:, -1], best=d2.min(1), terminal_hit=hit[:, -1], first=np.where(hit.any(1), hit.argmax(1) + 1, 0),
        in_radius=hit.sum(1), peak=peak - base[2], drop=peak - path[:, -1, 2],
        horizontal=np.linalg.norm(relative[:, -1, :2], axis=-1),
        vertical=relative[:, -1, 2], progress5=d2[:, 4],
        contact=(pads > 0).sum(1), bilateral=(pads == 2).sum(1),
        trajectory=path.astype(np.float32), pads=pads,
    )


def worker(job):
    source, row = job
    output = source.with_name(f"physics_{source.stem}_{row}.npz")
    if output.exists():
        return 0
    t = time.monotonic()
    with np.load(source) as bank:
        task = bank["task"][row]
        raw, mean = bank["raw"][row], bank["command"][row]
        cmds = np.concatenate([raw.reshape(-1, 25, 5), mean[None]])
        # CEM can score the same clipped command more than once.
        contiguous = np.ascontiguousarray(cmds)
        keys = contiguous.reshape(len(contiguous), -1).view(np.dtype((np.void, contiguous[0].nbytes))).ravel()
        _, unique, inverse = np.unique(keys, return_index=True, return_inverse=True)
        physical = simulate(bank["start_state"][row], bank["start"][row], bank["goal"][row], cmds[unique])
        result = {key: v[inverse] for key, v in physical.items()}
        save_npz(output, **result, task=task, step=bank["step"], seconds=time.monotonic() - t,
                 unique=len(unique), source_sha=digest(source))
    return len(unique)


def candidates(args):
    design = read(ROOT / "design.json")
    info = {r["id"]: r for r in design["cases"]}
    for filename in sorted(ROOT.glob(f"{args.phase}_*/bank_*.npz")):
        if args.seeds and filename.parent.name.split("_")[1] not in args.seeds:
            continue
        if args.modes and filename.parent.name.split("_")[-1] not in args.modes:
            continue
        if args.step is not None and int(filename.stem.split("_")[1]) != args.step:
            continue
        with np.load(filename) as bank:
            ids = bank["task"]
        for row, task in enumerate(ids):
            if args.direction and info[task]["direction"] != args.direction:
                continue
            if args.slots and info[task]["slot"] not in args.slots:
                continue
            output = filename.with_name(f"physics_{filename.stem}_{row}.npz")
            if not output.exists():
                yield filename, row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["val", "test"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--step", type=int)
    p.add_argument("--modes", nargs="+", choices=["base", "matched", "random"])
    p.add_argument("--seeds", nargs="+")
    p.add_argument("--slots", nargs="+", type=int)
    p.add_argument("--direction", choices=["lift", "lower"])
    args = p.parse_args()
    jobs = list(candidates(args))
    print("Replay jobs", len(jobs), flush=True)
    start = time.monotonic()
    n = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        for i, count in enumerate(pool.map(worker, jobs), 1):
            n += count
            if i % 12 == 0 or i == len(jobs):
                print("Replayed", i, "banks", n, "unique candidates", round(time.monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    main()
