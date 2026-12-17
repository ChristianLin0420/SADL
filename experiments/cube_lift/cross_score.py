"""Cross-score identical candidate banks and compare proposals from common later states."""

import argparse
import csv

import h5py
import numpy as np
import torch

from experiments.action_ranking.bank import advance, case_index, init_scene, restore, save_npz
from experiments.action_ranking.control import noises
from experiments.action_ranking.model import Frozen, encode, endpoint
from experiments.cube.data import env
from experiments.cube.frames import Images
from experiments.pusht.design import read
from experiments.pusht_confirm.device import verify
from .control import PACK, donors_for_pack, solve, verify_egl
from .design import DEST, ROOT, AUDIT_SLOTS, TOL
from .router import Library, Router, features

KEY = "4300_L"
# Use a fixed stride within each round, its top-ranked candidate and the mean.
SUBSET = np.ravel((np.arange(8)[:, None] * 160 + np.arange(0, 160, 10))).tolist()


def read_bank(mode, task, step):
    directory = ROOT / f"val_{KEY}_{mode}"
    file = directory / f"bank_{step}_{task // PACK * PACK:03}.npz"
    with np.load(file) as obj:
        rows = np.flatnonzero(obj["task"] == task)
        if len(rows) == 0:
            return None
        row = rows.item()
        return {k: obj[k][row] for k in ("raw", "score", "elite", "command", "start_state", "start", "goal")}


def counterfactual(sim, model, router, library, physical, goal, case):
    poses = physical["start_state"]
    restore(sim, poses)
    current = sim.render().copy()[None]
    # Preserve the production batch shape for this common-state replay.
    current = np.repeat(current, PACK, axis=0)
    goal = np.repeat(goal[None], PACK, axis=0)
    query = features(router.pixels(current), router.pixels(goal))
    z = encode(model.net, current)
    g = encode(model.net, goal)
    ids = np.repeat(case["id"], PACK)
    step = 3
    new = {}
    route = np.zeros(PACK, dtype=bool)
    route[0] = True
    for mode in ("matched", "random"):
        inject, eps, _ = donors_for_pack(library, query, route, ids, step, mode)
        plan, traces = solve(model, z, g, noises(ids, step), inject, eps, True)
        raw, scores, elites = [np.stack(values)[:, 0] for values in zip(*traces)]
        # The simulator state and initial cube pose stay the same across policies.
        new[mode] = dict(physical, raw=raw, score=scores, elite=elites, command=plan[0])
    return new


def cross(sim, models, start, goal, physical, use_full=False):
    ranked = np.asarray(physical["elite"])[:, 0] + 160 * np.arange(8)
    subset = list(range(1280)) if use_full else sorted(set(SUBSET) | set(ranked))
    indices = np.array([*subset, 1280])
    commands = np.concatenate([physical["raw"].reshape(-1, 25, 5), physical["command"][None]])[indices]
    current = physical["start_state"]
    image = []
    endpoints = []
    step5 = []
    for command in commands:
        restore(sim, current)
        for t, u in enumerate(command):
            pos = advance(sim, u)
            if t == 4:
                step5.append(pos)
        endpoints.append(pos)
        image.append(sim.render().copy())
    j = ((np.stack(endpoints) - physical["goal"]) ** 2).sum(-1)
    j5 = ((np.stack(step5) - physical["goal"]) ** 2).sum(-1)
    rows = []
    archived = {}
    for arm, model in models.items():
        z = encode(model.net, start[None])
        g = encode(model.net, goal[None])
        true = encode(model.net, np.stack(image))
        raw = torch.as_tensor(commands, device="cuda")
        pred = endpoint(model.net, z, model.normalized(raw)[None])[0]
        u = (pred - g).square().sum(-1).cpu().numpy().astype(float)
        v = (true - g).square().sum(-1).cpu().numpy().astype(float)
        opt, model_best, metric_best = int(j.argmin()), int(u.argmin()), int(v.argmin())
        slope = max(np.ptp(v), 1e-10) / max(np.ptp(j), 1e-12)
        d = u - slope * j
        epsilon = max(u[-1] - u.min(), 0.)
        bound = (epsilon + np.ptp(d)) / slope
        assert j[-1] - j.min() <= bound + 1e-10
        rows.append(dict(
            arm=arm, n=len(indices), oracle_m2=j[opt], v_choice_m2=j[metric_best], u_choice_m2=j[model_best],
            mean_m2=j[-1], mean_prefix_m2=j5[-1], v_regret_m2=j[metric_best] - j[opt],
            prediction_m2=j[model_best] - j[metric_best], averaging_m2=j[-1] - j[model_best],
            bound_m2=bound, certified=int(j[opt] + bound <= TOL ** 2), hit=int(j[-1] <= TOL ** 2),
        ))
        archived[f"u_{arm}"] = u
        archived[f"v_{arm}"] = v
    return rows, dict(indices=indices, j=j, prefix=j5, **archived)


@torch.inference_mode()
def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--step", type=int, choices=[0, 3], required=True)
    args = arg.parse_args()
    verify(0)
    verify_egl()
    torch.use_deterministic_algorithms(True)
    spec = read(ROOT / "design.json")
    models = {a: Frozen(f"4300_{a}", spec["checkpoints"][f"4300_{a}"]) for a in "ALC"}
    router, library, sim = Router(), Library(), env()
    cache = Images()
    out = ROOT / "analysis"
    out.mkdir(exist_ok=True)
    audit = []
    rows = [r for r in spec["cases"] if r["split"] == "val" and r["slot"] in AUDIT_SLOTS]
    with h5py.File(DEST, "r") as ds:
        for case in rows:
            task = case["id"]
            init_scene(sim, ds, case)
            baseline = read_bank("base", task, args.step)
            if baseline is None:
                continue
            restore(sim, baseline["start_state"])
            current = sim.render().copy()
            goal = cache([case_index(case) + 25])[0]
            banks = {"base": baseline}
            if args.step:
                with np.load(ROOT / "routing_val_4300_L.npz") as report:
                    routed = bool(report["route"][task])
                if routed:
                    banks.update(counterfactual(sim, models["L"], router, library, baseline, goal, case))
            else:
                for mode in ("matched", "random"):
                    other = read_bank(mode, task, 0)
                    if other is not None:
                        np.testing.assert_array_equal(other["start_state"], baseline["start_state"])
                        banks[mode] = other
            for mode, bank in banks.items():
                result, scores = cross(sim, models, current, goal, bank)
                for r in result:
                    audit.append(dict(task=task, direction=case["direction"], step=args.step, mode=mode, **r))
                save_npz(out / f"cross_{args.step}_{task}_{mode}.npz", **scores)
            print("Cross-score", task, args.step, list(banks), flush=True)
    with (out / f"cross_{args.step}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=audit[0].keys())
        writer.writeheader()
        writer.writerows(audit)
    sim.close()


if __name__ == "__main__":
    main()
