"""Budget-matched CEM with optional intact training proposals."""

import argparse
import os
import time

import h5py
import numpy as np
import torch

from experiments.action_ranking.bank import (
    advance, case_index, init_scene, restore, save_npz, state,
)
from experiments.action_ranking.control import (
    CANDIDATES, ELITES, ITERATIONS, cem as reference, noises,
)
from experiments.action_ranking.model import Frozen, encode, endpoint
from experiments.cube.data import env
from experiments.cube.frames import Images
from experiments.pusht.design import digest, read
from experiments.pusht_confirm.device import verify
from .design import DEST, ROOT, TOL
from .router import Library, Router, features

PACK = 8


class Contact:
    """Count distinct gripper pad bodies in contact with the cube."""

    def __init__(self, sim):
        self.sim = sim
        self.body = sim._model.body("object_0").id
        self.geom = sim._model.geom_bodyid
        self.pads = {
            idx: sim._model.body(idx).name.rsplit("/", 1)[-1].split("_", 1)[0]
            for idx in range(sim._model.nbody)
            if sim._model.body(idx).name.startswith("ur5e/robotiq/")
            and sim._model.body(idx).name.endswith("pad")
        }
        assert set(self.pads.values()) == {"left", "right"}

    def count(self):
        pads = set()
        for a, b in self.sim._data.contact.geom:
            x, y = self.geom[a], self.geom[b]
            if x == self.body and y in self.pads:
                pads.add(self.pads[y])
            if y == self.body and x in self.pads:
                pads.add(self.pads[x])
        return len(pads)


@torch.inference_mode()
def solve(model, current, goal, noise, inject, perturb, record=False):
    n = len(current)
    mean = torch.zeros((n, 25, 5), device="cuda")
    scale = torch.ones_like(mean)
    rows = torch.arange(n, device="cuda")[:, None]
    active = sorted(inject)
    traces = []
    for rnd, eps in enumerate(noise):
        cand = mean[:, None] + scale[:, None] * eps
        cand[:, 0] = mean
        if active and rnd < 4:
            for row in active:
                raw = inject[row]
                size = len(raw)
                if size:
                    norm = (torch.as_tensor(raw, device="cuda") - model.mean) / model.std
                    offset = torch.as_tensor(perturb[row][rnd, :size], device="cuda")
                    left = CANDIDATES - 40
                    cand[row, left:left + size] = norm
                    cand[row, left + 20:left + 20 + size] = norm + offset
        raw = (cand * model.std + model.mean).clip(-1, 1)
        z = endpoint(model.net, current, model.normalized(raw))
        cost = (z - goal[:, None]).square().sum(-1)
        idx = cost.topk(ELITES, largest=False).indices
        elite = cand[rows, idx]
        mean = elite.mean(1)
        scale = elite.std(1, correction=0).clamp_min(0.05)
        if record:
            traces.append((raw.cpu().numpy(), cost.cpu().numpy(), idx.cpu().numpy()))
    return (mean * model.std + model.mean).clip(-1, 1).cpu().numpy(), traces


def donors_for_pack(library, query, routes, ids, step, mode):
    inject, noise, donors = {}, {}, np.full((len(ids), 20), -1)
    if mode == "base":
        return inject, noise, donors
    for row in np.flatnonzero(routes):
        rng = np.random.default_rng(92600 + ids[row] * 17 + step)
        inject[row], ids_d = library.sample(query[row], rng, mode)
        donors[row, :len(ids_d)] = ids_d
        # The control and matched arm share the same perturbations.
        rng = np.random.default_rng(81211 + ids[row] * 17 + step)
        blocks = rng.normal(0, .1, (4, 20, 5, 5)).astype(np.float32)
        blocks[..., 4] = 0
        noise[row] = np.repeat(blocks, 5, axis=2)
    return inject, noise, donors


def prepare_cases(sim, rows, dataset, router, phase, routing_file=None):
    states, start, target, current = [], [], [], []
    goals = Images()([case_index(row) + 25 for row in rows])
    for row in rows:
        target.append(init_scene(sim, dataset, row))
        idx = case_index(row)
        states.append(state(sim))
        start.append(dataset["privileged_block_0_pos"][idx])
        current.append(sim.render().copy())
    current = np.stack(current)
    a = router.pixels(current)
    g = router.pixels(goals)
    dz, route = router.route(a, g)
    if routing_file is None:
        routing_file = ROOT / f"routing_{phase}.npz"
    save_npz(routing_file, tasks=[r["id"] for r in rows], estimate=dz,
             route=route, start=start, goal=target, input_sha=digest(ROOT / "router.json"))
    group = np.array([r["direction"] == "lift" for r in rows])
    print("Routing", phase, int(route[group].sum()), int(route[~group].sum()), flush=True)
    return np.stack(states), np.array(start), np.array(target), current, goals, g, route


def packs(n):
    for lo in range(0, n, PACK):
        original = np.arange(lo, min(lo + PACK, n))
        yield original, np.pad(original, (0, PACK - len(original)), mode="edge")


def cached_encoding(net, images):
    """Use fixed task batches so fallback execution preserves numerical inputs."""
    result = []
    for original, pack in packs(len(images)):
        result.append(encode(net, images[pack])[:len(original)])
    return torch.cat(result)


def save_bank(file, tasks, steps, stars, trace, poses, init, goal, ids, donors, dev):
    raw, score, elite = [np.stack(items, axis=1) for items in zip(*trace)]
    jj = np.flatnonzero(tasks)
    if not len(jj):
        return
    save_npz(file, raw=raw[jj], score=score[jj], elite=elite[jj], command=stars[jj],
             start_state=poses[jj], start=init[jj], goal=goal[jj], task=ids[jj],
             step=steps, donors=donors[jj], weights=dev)


def trial(model, simulator, rows, initial, router, library, mode, phase, gpu,
          first_only=False, reuse=True, observer=None):
    start_time = time.monotonic()
    scene, initial_xyz, target, current, goal_images, goal_xyz, route = initial
    image_goal = cached_encoding(model.net, goal_images)
    live_state, xyz = scene.copy(), initial_xyz.copy()
    current = current.copy()
    ids = np.array([r["id"] for r in rows])
    all_active = np.ones(len(rows), dtype=bool)
    cmd = np.full((len(rows), 50, 5), np.nan, dtype=np.float32)
    traj = np.full((len(rows), 50, 3), np.nan)
    grip = np.zeros((len(rows), 50), dtype=np.uint8)
    work = np.zeros(len(rows), dtype=int)
    hit_time = np.zeros(len(rows), dtype=int)
    retrieval = 0.
    solves = 0
    contact = Contact(simulator)
    dest = ROOT / f"{phase}_{model.key}_{mode}"
    dest.mkdir(exist_ok=True)
    reused = np.zeros(len(rows), dtype=bool)
    if mode != "base" and reuse and not first_only:
        with np.load(ROOT / f"{phase}_{model.key}_base" / "trial.npz") as base:
            assert np.array_equal(base["tasks"], ids)
            assert np.array_equal(base["route"], route)
            reused = ~route
            cmd[reused], traj[reused], grip[reused], work[reused], hit_time[reused] = (
                base[name][reused] for name in ("command", "tr", "contact", "work", "hit_time")
            )
        all_active[reused] = False
    trace_model = phase in ("val", "test") and model.key.endswith("_L")
    for step in range(1 if first_only else 10):
        for original, batch in packs(len(rows)):
            active = all_active[original]
            if not active.any():
                continue
            live = original[active]
            if step:
                for index in live:
                    restore(simulator, live_state[index])
                    current[index] = simulator.render()
            if step == 0:
                recording = np.array([phase == "val" or rows[i]["audit"] for i in batch])
            else:
                recording = np.array([
                    phase == "val" and step == 3 and rows[i]["slot"] in (0, 5, 10, 15) for i in batch
                ])
            if first_only:
                recording[:] = False
            recording[len(original):] = False
            recording[:len(original)] &= active
            recording &= trace_model
            t0 = time.monotonic()
            use = route[batch] & np.isin(batch, live)
            query = features(router.pixels(current[batch]), goal_xyz[batch]) if mode != "base" and use.any() else None
            inject, offsets, donors = donors_for_pack(library, query, use, ids[batch], step, mode)
            retrieval += time.monotonic() - t0
            z = encode(model.net, current[batch])
            noise = noises(ids[batch], step)
            plans, trace = solve(model, z, image_goal[batch], noise, inject, offsets,
                                 recording.any() or observer is not None)
            if observer is not None:
                observer.solve(step, ids[batch], active, live_state[batch], current[batch],
                               z, image_goal[batch], noise, trace, plans)
            if step == 0 and original[0] == 0 and mode == "base":
                model.w = torch.zeros((z.shape[-1], 3), device="cuda")
                other = reference(model, z, image_goal[batch], noise, False,
                                  dict(choice="xyz", scales={model.key: (1., 1.)}))
                assert np.array_equal(plans, other), "baseline CEM changed"
            if recording.any():
                save_bank(dest / f"bank_{step}_{original[0]:03}.npz", recording, step, plans, trace,
                          live_state[batch], xyz[batch], target[batch], ids[batch], donors, model.key)
            for slot, index in enumerate(original):
                if not all_active[index]:
                    continue
                restore(simulator, live_state[index])
                work[index] += CANDIDATES * ITERATIONS
                solves += 1
                for k, action in enumerate(plans[slot, :5]):
                    t = step * 5 + k
                    point = advance(simulator, action)
                    traj[index, t] = xyz[index] = point
                    cmd[index, t] = action
                    grip[index, t] = contact.count()
                    if np.linalg.norm(point - target[index]) <= TOL:
                        all_active[index] = False
                        hit_time[index] = t + 1
                        break
                live_state[index] = state(simulator)
                if observer is not None:
                    part = slice(step * 5, (step + 1) * 5)
                    observer.execute(step, ids[index], cmd[index, part], traj[index, part],
                                     live_state[index])
        if not all_active.any() or first_only:
            break
    file = dest / ("pilot.npz" if first_only else "trial.npz")
    save_npz(file, tasks=ids, tr=traj, command=cmd, contact=grip,
             start=initial_xyz, goal=target, work=work, hit_time=hit_time, route=route,
             seconds=time.monotonic() - start_time, retrieval_seconds=retrieval,
             uuid=gpu["cuda_uuid"], egl=gpu["egl_cuda_ordinal"], mode=mode, reused=reused)
    print(model.key, phase, mode, "hit", int((hit_time > 0).sum()), "solves", solves,
          "seconds", round(time.monotonic() - start_time, 2), flush=True)


def verify_egl():
    from mujoco.egl import egl_ext as egl

    # EGL_NV_device_cuda reports the CUDA ordinal for the selected EGL device.
    import ctypes
    egl_device_cuda = 0x323A
    ext = egl.eglGetProcAddress(b"eglQueryDeviceAttribEXT")
    assert ext, "EGL renderer has no device attribute query"
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t))(ext)
    device = egl.eglQueryDevicesEXT()[0]
    ordinal = ctypes.c_ssize_t(-1)
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "0"
    assert query(device, egl_device_cuda, ctypes.byref(ordinal)) and ordinal.value == 0
    return ordinal.value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["val", "test"])
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", choices=["base", "matched", "random"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--replay-fallback", action="store_true")
    args = ap.parse_args()
    if args.modes is None:
        args.modes = ["base", "matched", "random"] if args.phase == "val" else ["base", "matched"]
    if args.phase == "test":
        assert read(ROOT / "development_decision.json")["advance"]
        assert set(args.modes) <= {"base", "matched"}
    if args.replay_fallback and all(
        (ROOT / f"{args.phase}_fallback_{key}_matched" / "trial.npz").exists() for key in args.keys
    ):
        print("Independent fallback trials already recorded.", flush=True)
        return
    torch.use_deterministic_algorithms(True)
    gpu = verify(0)
    gpu["egl_cuda_ordinal"] = verify_egl()
    design = read(ROOT / "design.json")
    rows = [r for r in design["cases"] if r["split"] == args.phase]
    if args.pilot:
        rows = rows[:PACK]
    sim = env()
    router, library = Router(), Library()
    with h5py.File(DEST, "r") as data:
        phase = "pilot" if args.pilot else args.phase
        initial = prepare_cases(sim, rows, data, router, phase + "_" + args.keys[0])
    for key in args.keys:
        model = Frozen(key, design["checkpoints"][key])
        for mode in args.modes:
            if args.replay_fallback:
                path = ROOT / f"{phase}_fallback_{key}_matched" / "trial.npz"
                if not path.exists():
                    trial(model, sim, rows, initial, router, library, "matched", phase + "_fallback", gpu, False, False)
                break
            done = ROOT / f"{phase}_{key}_{mode}" / ("pilot.npz" if args.pilot else "trial.npz")
            if not done.exists():
                trial(model, sim, rows, initial, router, library, mode, phase, gpu, args.pilot)
        del model
    sim.close()


if __name__ == "__main__":
    main()
