"""Fresh 512 starts. Preserve the archived decision training/calibration data and all bank logic."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import json, hashlib
import numpy as np
from pathlib import Path
from experiments.cpa_decision import tasks as ref
from .core import init, D, R, read, atomic_json, sha


def worker():
    ref.R = R
    ref.init()


def main():
    b = init("bank")
    pilot = read(D.parent / "pusht/evidence/split.json")
    meta = read(ref.D / "tasks.json")
    assert not set(pilot["episodes"]) & set(meta["episodes"])
    skip = set(pilot["episodes"] + meta["episodes"])
    ids = np.array(
        [
            int(i)
            for i in np.random.default_rng(819230).permutation(b.ids["test"])
            if i not in skip and b.lengths[i] >= 41
        ][:512]
    )
    assert len(set(ids)) == 512
    offsets = b.offset[ids] + (b.lengths[ids] - 40) // 2
    start = b.file["state"][:][offsets]
    cmd = b.file["action"][:][offsets[:, None] + np.arange(35)]
    b.file.close()
    assert np.isfinite(cmd).all()
    with ProcessPoolExecutor(
        4, mp_context=mp.get_context("spawn"), initializer=worker
    ) as pool:
        out = []
        for i, row in enumerate(
            pool.map(ref.episode, zip(range(20000, 20512), start, cmd), chunksize=4)
        ):
            out.append(row)
            if i % 64 == 0:
                print("bank", i, flush=True)
    a, y, x, s, g, initial, goal = map(np.stack, zip(*out))
    v = ref.distances(x, g[:, None])
    labels = np.stack(
        [
            (v[..., 0] < 20) & (v[..., 1] < np.pi / 9),
            v[..., 2] < 20,
            (v[..., 3] < 20) & (v[..., 1] < np.pi / 9),
            ref.distances(x, s[:, None])[..., 3] > 5,
        ],
        -1,
    )
    np.savez_compressed(
        R / "test.npz",
        actions=a,
        context=cmd[:, :10],
        visible=x,
        source=s,
        target=g,
        labels=labels,
    )
    np.savez_compressed(R / "test_truth.npz", outcomes=y, initial=initial, goal=goal)
    files = [
        R / "test.npz",
        R / "test_truth.npz",
        ref.D / "fit.npz",
        ref.D / "test.npz",
        ref.D / "test_truth.npz",
        Path(ref.__file__),
    ]

    def digest(paths):
        h = hashlib.sha256()
        for f in paths:
            h.update(f.read_bytes())
        return h.hexdigest()

    atomic_json(
        D / "bank.json",
        dict(
            episodes=ids.tolist(),
            offsets=offsets.tolist(),
            files={str(f): sha(f) for f in files},
            fresh=digest([R / f"frame{i}.npy" for i in range(20000, 20512)]),
            prior=digest([ref.R / f"frame{i}.npy" for i in range(1024)]),
        ),
    )
    print("bank complete", flush=True)


if __name__ == "__main__":
    main()
