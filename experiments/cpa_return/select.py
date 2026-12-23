"""Policies fixed by validation before opening held-out outcomes."""

import numpy as np
from pathlib import Path
import json, sys

seeds = [3072, 3073, 3074]
pool = "mse rank setloss worst score fork action weighted prior bc".split()
grid = [0, 0.05, 0.10, 0.20, 0.40, 1e20]


def own(a):
    return np.stack([a[:, ::2, :8], a[:, 1::2, 8:]], 2).reshape(len(a), -1, 8)


def choose(s, m):
    return s.argmax(-1) * ((s.max(-1) - s[..., 0]) > m)


def val(q, i):
    return np.take_along_axis(q, i[..., None], -1)[..., 0]


def select(path):
    def stack(pattern, key):
        return np.stack([np.load(path / pattern.format(s))[key] for s in seeds])

    y = stack("extra{}.npz", "y")[:, 768:]
    q = own(
        np.concatenate([np.load(path / f"pair{k}.npz")["y"] for k in [0, 1]])[
            None, 1024:1536
        ]
    )
    lock = {}
    for dom, tgt, n in [("paired", q, "paireds"), ("native", y, "experts")]:
        temp = {}
        for f in sorted((path / "runs").glob("3072_*.npz")):
            arm = f.stem.split("_")[1]
            x = stack("runs/{}_" + arm + ".npz", n)
            if dom == "paired":
                x = own(x[:, :512])
            win, m = max(
                (float(val(np.broadcast_to(tgt, x.shape), choose(x, i)).mean()), i)
                for i in grid
            )
            temp[arm] = dict(value=win, margin=m)
        best = max(pool, key=lambda a: temp[a]["value"])
        lock[dom] = dict(best=best, decision=temp)
    return lock


if __name__ == "__main__":
    path = Path(sys.argv[1])
    lock = select(path)
    (path / "select.json").write_text(json.dumps(lock, indent=2))
    for k, t in lock.items():
        print(k, t["best"], t["decision"][t["best"]], t["decision"]["cpa"])
