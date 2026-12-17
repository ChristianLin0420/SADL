"""Replay fixed Cube goals with the frozen policy, no test actions or state cost."""

import os
import sys
import time
from pathlib import Path
import numpy as np
import hydra
import torch
import hdf5plugin  # noqa: F401
from omegaconf import OmegaConf
from experiments.pusht.design import digest, read, problems
from experiments.pusht_confirm.device import verify
from .prior import VisualPrior
from .match import ROOT as OUT
from experiments.cube.train import load, owner, ROOT, DEST
from train_mixed import atomic_json
from utils import RawZeroActionProcessor
from sic_solver import TimedCEMSolver
from eval import action_history as ch
import stable_worldmodel as swm
import stable_pretraining as spt
from torchvision.transforms import v2 as T

PARAM = dict(
    num_samples=300,
    n_steps=30,
    topk=30,
    batch_size=1,
    device="cuda",
    seed=42,
    var_scale=1.0,
)
PLAN = dict(horizon=5, action_block=5, receding_horizon=1)
CFG = Path("src/model/config/eval/cube.yaml")


def record(e, rows):
    original = e.step
    target = e.set_target_pos
    installed = False

    def install(**kwargs):
        nonlocal installed
        value = target(**kwargs)
        assert not installed
        installed = True
        return value

    e.set_target_pos = install

    def trace(action):
        out = original(action)
        if not installed:  # reset() performs random settling steps
            return out
        # Preserve the physical endpoint and first-hit semantics independently.
        x = e._data.joint("object_joint_0").qpos[:3].copy()
        goal = e._data.mocap_pos[e._cube_target_mocap_ids[0]]
        rows.append(dict(pos=x.tolist(), goal=goal.tolist(), hit=bool(out[2])))
        return out

    e.step = trace


def run(key, kind):
    assert kind in ("pure", "guide", "retrieve")
    params = dict(PARAM, var_scale=0.35 if kind == "guide" else 1.0)
    tick = time.monotonic()
    seed = int(key[:4])
    dev = seed == 4299
    device = owner(seed)
    assert int(os.environ["MUJOCO_EGL_DEVICE_ID"]) == device
    receipt = verify(device)
    torch.manual_seed(42)
    np.random.seed(42)
    old = key[-1] in "AES"
    path = (ROOT if old else OUT) / key
    dest = OUT / "plans" / key
    dest.mkdir(exist_ok=True, parents=True)
    if not dev:
        assert digest(OUT / "planner_design.json")
        for f, h in read(OUT / "planner_design.json").items():
            assert digest(f) == h
        expected = (
            read(ROOT / "finals.json")[key]["snap"]["100"]["sha"]
            if old
            else read(OUT / "finals.json")[key]["weights"]
        )
        assert digest(path / "p100.pt") == expected
    cfg = OmegaConf.load(CFG)
    data = read(ROOT / "data.json")
    ids = (
        read(ROOT / "smoke.json")["splits"]["test"]
        if dev
        else read(ROOT / "split.json")["plan"]
    )
    tasks = problems(np.full(10000, 201), ids, len(ids)) if dev else data["planning"]
    ep, starts = map(list, zip(*tasks))
    assert sorted(ep) == ids
    cfg.world.num_envs = len(ep)
    cfg.world.max_episode_steps = 100
    ds = swm.data.HDF5Dataset(
        path=DEST,
        keys_to_load=[
            "pixels",
            "action",
            "qpos",
            "qvel",
            "privileged_block_0_pos",
            "privileged_block_0_quat",
        ],
    )
    world = swm.World(**cfg.world, image_shape=(224, 224))
    model = hydra.utils.instantiate(read(path / "contract.json")["config"])
    model.load_state_dict(load(path / "p100.pt"))
    model.cuda().eval().requires_grad_(False)
    model.set_actor_warmstart(False)
    model.interpolate_pos_encoding = True
    proc = RawZeroActionProcessor(np.array(data["mean"]), np.array(data["std"]))
    image = T.Compose(
        [
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(**spt.data.dataset_stats.ImageNet),
            T.Resize(224),
        ]
    )
    bank = None
    if kind == "pure":
        solver = TimedCEMSolver(model=model, **params)
    else:
        solver = VisualPrior(model=model, **params)
        bank = solver.build(proc, ep, kind)
        print("Bank", bank, flush=True)
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=swm.PlanConfig(**PLAN),
        process={"action": proc},
        transform={"pixels": image, "goal": image},
    )
    policy, history = ch.wrap_policy(
        policy, ds, ep, starts, ch.HistorySpec(0, 5), placeholder="nan"
    )
    world.set_policy(policy)
    rows = [[] for _ in ep]
    for i, x in enumerate(world.envs.envs):
        record(x.unwrapped, rows[i])
    metrics = world.evaluate(
        dataset=ds,
        start_steps=starts,
        goal_offset=25,
        eval_budget=50,
        episodes_idx=ep,
        callables=OmegaConf.to_container(cfg.eval.callables, resolve=True),
        video=None,
    )
    raw = metrics["episode_successes"].astype(bool).tolist()
    records = []
    import h5py

    with h5py.File(DEST, "r") as f:
        for (e, s), seq, hit in zip(tasks, rows, raw):
            pos = f["privileged_block_0_pos"][e * 201 + s : e * 201 + s + 26]
            assert len(seq) > 0 and len(seq) <= 50 and any(v["hit"] for v in seq) == hit
            assert all(np.allclose(v["goal"], pos[-1], atol=1e-6) for v in seq)
            for v in seq:
                assert v["hit"] == bool(
                    np.linalg.norm(np.subtract(v["pos"], v["goal"])) <= 0.04
                )
            records.append(
                dict(
                    episode=e,
                    start=s,
                    initial=pos[0].tolist(),
                    goal=pos[-1].tolist(),
                    success=hit,
                    trace=seq,
                )
            )
    assert len(solver.timing_history) == 10
    assert abs(metrics["success_rate"] - 100 * np.mean(raw)) < 1e-6
    assert (
        not history["current_dataset_row_action_used"]
        and not history["target_action_visible"]
    )
    result = dict(
        gpu=receipt,
        weights=digest(path / "p100.pt"),
        solver=params,
        kind=kind,
        bank=bank,
        witness=getattr(solver, "witness", None),
        design=None if dev else digest(OUT / "planner_design.json"),
        plan=PLAN,
        history=history,
        solves=solver.timing_history,
        success=raw,
        rows=records,
        seconds=time.monotonic() - tick,
    )
    atomic_json(dest / (kind + ".json"), result)
    print("Verified CEM", key, sum(raw), len(raw), result["seconds"], flush=True)
    for e in world.envs.envs:
        if e.unwrapped._renderer is not None:
            e.unwrapped._renderer.close()
    world.close()


if __name__ == "__main__":
    run(*sys.argv[1:])
