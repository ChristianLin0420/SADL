"""Training-only branches. The simulator supplies rendered observations, no truth labels."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import json, hashlib
import numpy as np
import h5py, hdf5plugin
from experiments.cpa_decision import tasks as ref

T = Path("docs/mh_peira/conditional/dynamic")
R = Path("runs/dynamic")
OLD = Path("runs/visual")


def init():
    ref.R = R
    ref.init()


def episode(arg):
    i, start, u = arg
    a, _, x, s, g, _, _ = ref.episode(arg)
    return np.load(R / f"frame{i}.npy"), a, x, s, g


def center(x):
    return x - x.mean(1, keepdims=True)


def residualize(a, src, goal, y):
    # Only positions of the pusher and command trajectories enter nuisance fitting.
    p = src[:, None, :2] / 512.0
    dest = goal[:, None, :2] / 512.0
    path = p[:, :, None] + np.cumsum(a, axis=2)[:, :, 4::5] / (512 / 41)
    err = path - dest[:, :, None]
    x = np.concatenate(
        [
            path.reshape(*a.shape[:2], -1),
            np.linalg.norm(err, axis=-1),
            np.linalg.norm(a, axis=-1).mean(2, keepdims=True),
        ],
        2,
    )
    x = center(x)
    pred = np.empty_like(y, dtype=float)
    for k in range(4):
        take = np.arange(len(y)) % 4 == k
        train = (np.arange(len(y)) < 256) & ~take
        xx = x[train].reshape(-1, x.shape[-1])
        w = np.linalg.solve(
            xx.T @ xx + np.eye(xx.shape[-1]),
            xx.T @ center(y[train]).reshape(-1, y.shape[-1]),
        )
        pred[take] = x[take] @ w
    return center(y) - pred


def main():
    parts = json.loads((T / "gpu0/partition.json").read_text())
    assert parts == json.loads((T / "gpu1/partition.json").read_text())
    ids = np.array(parts["branches"] + parts["head_fit"] + parts["guard"])
    with h5py.File("/root/shared_wm_data/hf/datasets/pusht_expert_train.h5", "r") as f:
        i = f["ep_offset"][:][ids] + (f["ep_len"][:][ids] - 40) // 2
        start = f["state"][:][i]
        cmd = f["action"][:][i[:, None] + np.arange(35)]
    assert np.isfinite(cmd).all()
    with ProcessPoolExecutor(
        3, mp_context=mp.get_context("spawn"), initializer=init
    ) as p:
        out = list(p.map(episode, zip(range(512), start, cmd), chunksize=4))
    frames, a, x, s, g = map(np.stack, zip(*out))
    dist = ref.distances(x, g[:, None])
    hit = ((dist[..., 0] < 20) & (dist[..., 1] < np.pi / 9)).astype(float)
    obj = ((dist[..., 3] < 20) & (dist[..., 1] < np.pi / 9)).astype(float)
    motion = ref.distances(x, s[:, None])[..., 3] > 5
    y = np.stack([hit, obj, motion], 2)
    targets = residualize(a, s, g, y)
    assert np.max(abs(targets.mean(1))) < 1e-6
    np.savez_compressed(
        R / "aux.npz",
        frames=frames,
        actions=a,
        source=s,
        target=g,
        visible=x,
        y=y,
        residual=targets,
        context=cmd[:, :10],
    )
    obs = np.load(OLD / "frames.npy", mmap_mode="r")
    ids = np.r_[512:768, 1024:1280]
    v = np.array([ref.visible(im) for im in obs[ids].reshape(-1, 224, 224, 3)]).reshape(
        512, 8, 5
    )
    np.save(R / "visual.npy", v)
    info = dict(
        episodes=512,
        candidates=32,
        commands=25,
        observations=len(x) * 32,
        motion=float(motion.mean()),
        hit=float(hit.mean()),
        object_hit=float(obj.mean()),
        motion_support=int((motion.min(1) != motion.max(1)).sum()),
        fallback=int(
            ((v[:, :, :2] == 256).all(2) | (v[:, :, 2:4] == 256).all(2)).sum()
        ),
        hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [R / "aux.npz", R / "visual.npy", R / "sweeps.npz"]
        },
    )
    (T / "training_data.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    main()
