"""Check the shared first-round demonstrations once across checkpoint seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from experiments.action_ranking.bank import advance, restore, save_npz
from experiments.pusht.design import read
from . import replay
from .design import ROOT, SEEDS, TOL


def one_goal(job):
    phase, offset, row = job
    task = row["id"]
    pack = (task - offset) // 8 * 8
    existing = []
    physics = {}
    for seed in SEEDS:
        directory = ROOT / f"{phase}_{seed}_L_matched"
        bank = directory / f"bank_0_{pack:03}.npz"
        if not bank.exists():
            continue
        with np.load(bank) as obj:
            loc = np.flatnonzero(obj["task"] == task)
            if not len(loc):
                continue
            i = loc.item()
            actions = obj["raw"][i, 0, 120:]
            scene = obj["start_state"][i]
            goal = obj["goal"][i]
        for index, command in enumerate(actions):
            signature = (scene.tobytes(), goal.tobytes(), command.tobytes())
            if signature not in physics:
                restore(replay.SIM, scene)
                for u in command:
                    pos = advance(replay.SIM, u)
                physics[signature] = np.linalg.norm(pos - goal) <= TOL
            if physics[signature]:
                save_npz(directory / f"witness_{task:03}.npz", task=task, hit=True, winner=120 + index,
                         tested=index + 1, simulations=0)
                existing.append(seed)
                break
    return task, len(existing), len(physics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", default="val", nargs="?", choices=["val", "test"])
    phase = parser.parse_args().phase
    if phase == "test":
        assert read(ROOT / "development_decision.json")["advance"]
    cases = [r for r in read(ROOT / "design.json")["cases"] if r["split"] == phase]
    jobs = [(phase, cases[0]["id"], r) for r in cases if r["direction"] == "lift"
            and (phase == "val" or r["audit"])]
    with ProcessPoolExecutor(max_workers=2, initializer=replay.init) as pool:
        for row in pool.map(one_goal, jobs):
            print("Terminal witnesses", *row, flush=True)


if __name__ == "__main__":
    main()
