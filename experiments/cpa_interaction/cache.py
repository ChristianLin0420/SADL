"""Exclusive ordinary training episodes, with visible color-moment cues."""

from pathlib import Path
import numpy as np, json, hashlib
from concurrent.futures import ProcessPoolExecutor
from experiments.cpa_decision.tasks import visible

J = Path("docs/mh_peira/conditional/interaction")
R = Path("runs/cross")
F = Path("runs/fast")


def read(p):
    return json.loads(p.read_text())


def write(p, d):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def digest(p):
    with open(p, "rb") as f:
        h = hashlib.sha256()
        while b := f.read(2**22):
            h.update(b)
    return h.hexdigest()


def fill(job):
    inp, out, a, i = job
    raw = np.load(inp, mmap_mode="r")
    arr = np.load(out, mmap_mode="r+")
    cues = []
    for j, start in enumerate(a):
        x = raw[start : start + 40 : 5]
        arr[i + j] = x
        cues.append([visible(v) for v in x])
    return np.array(cues)


def main():
    root = Path("runs/gate2a")
    split = read(root / "episodes.json")["splits"]
    info = read(root / "data.json")
    old = read(J.parent / "dynamic/gpu0/partition.json")
    ids = old["training"]
    length = np.array(info["lengths"])
    off = np.r_[0, np.cumsum(length)]
    rng = np.random.default_rng(752012)
    ids = np.array(sorted([i for i in rng.permutation(ids) if length[i] >= 41][:8192]))
    assert len(ids) == 8192 and set(ids) <= set(split["train"])
    a = off[ids] + rng.integers(length[ids] - 39)
    order = np.argsort(a)
    assert np.array_equal(order, np.arange(len(ids)))
    path = F / "clips.npy"
    src = root / ("train-" + digest(root / "episodes.json") + ".npy")
    np.lib.format.open_memmap(
        path, "w+", dtype=np.uint8, shape=(len(ids), 8, 224, 224, 3)
    )
    with ProcessPoolExecutor(5) as pool:
        v = []
        for n, q in enumerate(
            pool.map(
                fill, [(src, path, a[i : i + 64], i) for i in range(0, len(a), 64)]
            )
        ):
            v.append(q)
            if n % 16 == 0:
                print(n, flush=True)
    x = np.concatenate(v)
    ok = ~(((x[:, :, :2] == 256).all(2) | (x[:, :, 2:4] == 256).all(2)).any(1))
    p = np.linalg.norm(np.diff(x[:, :, :2], axis=1), axis=2).sum(1)
    b = np.linalg.norm(np.diff(x[:, :, 2:4], axis=1), axis=2).sum(1)
    t = abs(np.angle(np.exp(1j * np.diff(x[:, :, 4], axis=1)))).sum(1)
    score = p / (10 + b + 50 * t)
    comp = np.argsort(np.where(ok, score, -np.inf))[-1536:]
    normal = np.setdiff1d(np.flatnonzero(ok), comp)
    assert ok[comp].all()
    np.savez(R / "training.npz", cues=x, normal=normal, comp=comp, starts=a)
    mean = lambda ix: [float(np.mean(v[ix])) for v in (p, b, t)]
    write(
        J / "cache.json",
        dict(
            episodes=ids.tolist(),
            starts=a.tolist(),
            normal=len(normal),
            challenge=len(comp),
            motion=[mean(normal), mean(comp)],
            sha=digest(R / "training.npz"),
        ),
    )
    print("READY", len(normal), mean(normal), mean(comp))


if __name__ == "__main__":
    main()
