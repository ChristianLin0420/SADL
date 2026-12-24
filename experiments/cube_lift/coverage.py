"""Determine exact terminal coverage with a short circuit on the first hit."""

import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np

from experiments.action_ranking.bank import advance, restore, save_npz
from experiments.pusht.design import read
from . import replay
from .design import ROOT, SEEDS, TOL


def candidates_by_preference(raw, score, mode):
    # This affects evaluation work only. All 1,280 are exhausted on a miss.
    priority = np.argsort(score.ravel(), kind="stable")
    if mode != "base":
        intact = np.concatenate([np.arange(120, 140) + 160 * j for j in range(4)])
        priority = np.r_[intact, priority]
    yield from priority


def one_goal(job):
    phase, task, modes, slot = job
    known = {}
    start_time = time.monotonic()
    width = task if phase == "val" else task - 96
    pack = width // 8 * 8
    for seed in SEEDS:
        for mode in modes:
            root = ROOT / f"{phase}_{seed}_L_{mode}"
            file = root / f"bank_0_{pack:03}.npz"
            out = root / f"coverage_{task:03}.npz"
            if out.exists() or out.with_name(f"witness_{task:03}.npz").exists():
                continue
            if mode != "base" and not (root / "trial.npz").exists():
                # A ready bank can be used as soon as the solve exists.
                if not file.exists():
                    continue
            if not file.exists():
                continue
            with np.load(file) as archive:
                found = np.flatnonzero(archive["task"] == task)
                if len(found) == 0:
                    continue
                row = found.item()
                scene = archive["start_state"][row]
                goal = archive["goal"][row]
                start_state_bytes = scene.tobytes()
                score = archive["score"][row]
                raw = archive["raw"][row].reshape(-1, 25, 5)
            audit = file.with_name(f"physics_{file.stem}_{row}.npz")
            if audit.exists():
                with np.load(audit) as result:
                    hit = bool(result["terminal_hit"][:-1].any())
                    tested = len(raw)
                    simulations = 0
                    winner = int(np.flatnonzero(result["terminal_hit"][:-1])[0]) if hit else -1
                save_npz(out, task=task, hit=hit, winner=winner, tested=tested, simulations=simulations)
                continue
            winner, tested, simulations = -1, 0, 0
            seen = set()
            for j in candidates_by_preference(raw, score, mode):
                if j in seen:
                    continue
                seen.add(j)
                tested += 1
                command = raw[j]
                k = (start_state_bytes, command.tobytes())
                if k in known:
                    hit = known[k]
                else:
                    restore(replay.SIM, scene)
                    for u in command:
                        pos = advance(replay.SIM, u)
                    hit = bool(np.linalg.norm(pos - goal) <= TOL)
                    known[k] = hit
                    simulations += 1
                if hit:
                    winner = int(j)
                    break
            if winner < 0:
                assert tested == len(raw)
            save_npz(out, task=task, hit=winner >= 0, winner=winner, tested=tested, simulations=simulations)
    return task, round(time.monotonic() - start_time, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["val", "test"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--modes", nargs="+", default=["base", "matched"])
    ap.add_argument("--slots", nargs="+", type=int)
    args = ap.parse_args()
    if args.phase == "test":
        assert read(ROOT / "development_decision.json")["advance"]
    spec = read(ROOT / "design.json")
    rows = [r for r in spec["cases"] if r["split"] == args.phase and r["direction"] == "lift"]
    if args.slots:
        rows = [r for r in rows if r["slot"] in args.slots]
    if args.phase == "test":
        rows = [r for r in rows if r["audit"]]
    jobs = [(args.phase, r["id"], args.modes, r["slot"]) for r in rows]
    print("Coverage tasks", len(jobs), flush=True)
    with (ROOT / f"coverage_{args.phase}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from .analyze import coverage_labels, read_routing

        goals = {r["id"]: r for r in spec["cases"]}
        routing, _ = read_routing(ROOT, args.phase, goals)
        _, status = coverage_labels(ROOT, args.phase, goals, routing)
        if not args.slots and set(args.modes) == {"base", "matched"} and status["measured"] == status["possible"]:
            print("All terminal labels already recorded.", flush=True)
            return
        with ProcessPoolExecutor(max_workers=args.workers, initializer=replay.init) as pool:
            for i, (task, seconds) in enumerate(pool.map(one_goal, jobs), 1):
                print("Coverage reviewed", i, "task", task, "worker seconds", seconds, flush=True)


if __name__ == "__main__":
    main()
