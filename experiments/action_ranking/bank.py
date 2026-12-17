"""Create and replay a shared action bank from fixed simulator states."""

import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import mujoco
import numpy as np
from experiments.cube.data import env, collision
from experiments.cube.frames import DEST, ROOT as CUBE
from experiments.pusht.design import digest, freeze, read

ROOT = Path("runs/action_ranking")
SEEDS = tuple(range(4300, 4312))
ARMS = "AELCS"
POOL = 128
SIG = mujoco.mjtState.mjSTATE_INTEGRATION


def tasks(data):
    split = read(CUBE / "split.json")
    rng = np.random.default_rng(612031)
    xyz = data["privileged_block_0_pos"][:].reshape(-1, 201, 3)
    dz = xyz[:, 25:, 2] - xyz[:, :-25, 2]
    selected = []
    for partition, n in [("val", 12), ("test", 16)]:
        visited = set()
        for label, sign in [("lift", 1), ("lower", -1)]:
            count = 0
            for ep in rng.permutation(split[partition]):
                times = np.flatnonzero(sign * dz[ep] > 0.04)
                if ep in visited or not len(times):
                    continue
                start = rng.choice(times)
                selected.append(dict(id=len(selected), split=partition, direction=label, ep=int(ep), start=int(start)))
                visited.add(ep)
                count += 1
                if count == n:
                    break
            assert count == n
    assert len({r["ep"] for r in selected}) == 56
    return selected


def manifest():
    ROOT.mkdir(exist_ok=True)
    with h5py.File(DEST, "r") as data:
        cases = tasks(data)
    refs = read(CUBE / "finals.json")
    new = read(Path("runs/correspondence/finals.json"))
    checkpoints = {}
    for s in SEEDS:
        for arm in ARMS:
            key = f"{s}_{arm}"
            if arm in "LC":
                path = Path("runs/correspondence") / key
                expected = new[key]["weights"]
            else:
                path = CUBE / key
                expected = refs[key]["snap"]["100"]["sha"]
            assert digest(path / "p100.pt") == expected
            checkpoints[key] = dict(path=str(path), weight=expected, contract=digest(path / "contract.json"))
    files = [CUBE / "split.json", CUBE / "data.json", Path("docs/mh_peira/action_ranking/PROTOCOL.md")]
    files.extend(sorted(Path("experiments/action_ranking").glob("*.py")))
    freeze(ROOT / "design.json", dict(tasks=cases, checkpoints=checkpoints, files={str(p):digest(p) for p in files}))
    print("Frozen", len(cases), len(checkpoints), flush=True)


def proposals(data, row):
    rng = np.random.default_rng(503111 + row["id"])
    info = read(CUBE / "data.json")
    mu, sd = np.array(info["mean"]), np.array(info["std"])
    std = rng.standard_normal((64, 25, 5))
    std[0] = 0
    coherent = rng.standard_normal((32, 5, 5))
    for k in range(1, 5):
        coherent[:, k] = .8*coherent[:, k-1] + .6*coherent[:, k]
    train = read(CUBE / "split.json")["train"]
    donated = rng.choice(train, size=32, replace=False)*201 + rng.integers(0, 176, 32)
    snippets = np.stack([data["action"][i:i+25] for i in donated])
    idx = row["ep"]*201 + row["start"]
    expert = data["action"][idx:idx+25]
    near_expert = expert + rng.normal(0,.1,(8,25,5))
    near_expert[0] = expert
    raw = np.concatenate([std*sd+mu, np.repeat(coherent,5,axis=1)*sd+mu, snippets, near_expert])
    assert raw.shape == (136,25,5) and np.isfinite(raw).all()
    return raw.clip(-1,1).astype("f"), donated


def case_index(row):
    return row["ep"]*201 + row["start"]


def init_scene(sim, data, row):
    i = case_index(row)
    sim.reset(seed=row["ep"])
    sim.set_state(data["qpos"][i], data["qvel"][i])
    target = data["privileged_block_0_pos"][i+25].copy()
    # Scoring is performed explicitly, with the goal marker kept invisible.
    start_img = sim.render().copy()
    sim.set_target_pos(0,target,data["qpos"][i+25,17:21])
    assert np.array_equal(start_img,sim.render())
    return target


def state(sim):
    x = np.empty(mujoco.mj_stateSize(sim._model, SIG))
    mujoco.mj_getState(sim._model, sim._data, x, SIG)
    return x


def restore(sim, x):
    mujoco.mj_setState(sim._model,sim._data,x,SIG)
    mujoco.mj_forward(sim._model,sim._data)


def advance(sim, action):
    # The Cube step's physics, skipping observation construction and reward.
    sim.set_control(action)
    mujoco.mj_step(sim._model,sim._data,nstep=sim._n_steps)
    mujoco.mj_rnePostConstraint(sim._model,sim._data)
    return sim._data.joint("object_joint_0").qpos[:3].copy()


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def simulate(sim, dataset, row, check):
    idx = case_index(row)
    target = init_scene(sim,dataset,row)
    initial = state(sim)
    raw, donors = proposals(dataset,row)
    pos = np.empty((len(raw),25,3))
    touch = np.empty((len(raw),25),dtype=bool)
    images = np.empty((len(raw),224,224,3),dtype=np.uint8)
    for j, seq in enumerate(raw):
        restore(sim,initial)
        for k, command in enumerate(seq):
            pos[j,k] = advance(sim,command)
            touch[j,k] = check()
        images[j] = sim.render()
    restore(sim,initial)
    # Independently compare the standard environment step and our headless path.
    for k, command in enumerate(raw[POOL]):
        obs,*_ = sim.step(command)
        np.testing.assert_allclose(sim._data.joint("object_joint_0").qpos[:3],pos[POOL,k],atol=1e-9,rtol=1e-8)
    save_npz(ROOT / f"bank_{row['id']:02d}.npz", raw=raw, donated=donors, pos=pos, touch=touch, images=images,
             start=dataset["pixels"][idx], goal=dataset["pixels"][idx+25], target=target, xyz0=dataset["privileged_block_0_pos"][idx])
    print(row, "expert endpoint error cm", 100*np.linalg.norm(pos[POOL,-1]-target),flush=True)


def build(slot, shards):
    sim = env()
    check = collision(sim)
    with h5py.File(DEST,"r") as d:
        for row in read(ROOT/"design.json")["tasks"][slot::shards]:
            if not (ROOT/f"bank_{row['id']:02d}.npz").exists():
                simulate(sim,d,row,check)
    sim.close()


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        manifest()
    else:
        build(*map(int,sys.argv[1:]))
