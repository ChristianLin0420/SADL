"""Recompute historical checkpoints in memory without changing past releases."""

from .common import E, PRIOR
from experiments.joint import stability, geometry
from experiments.joint.geometry import SEEDS, setup, guards, bound
import tempfile, shutil, numpy as np, pandas as pd
from pathlib import Path


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copyfile(PRIOR / "moments.npz", root / "moments.npz")
        stability.E = root
        stability.run()
        a = pd.read_csv(root / "stability.csv")
        b = pd.read_csv(PRIOR / "stability.csv")
        print((a - b).abs().max())
        a.to_csv(E / "replay.csv", index=False)
    cap = []
    for i, s in enumerate(SEEDS):
        gen, t, _, _ = setup(i)
        _, d, v = guards(i, gen)
        for k in (3, 4):
            u, r, m = bound(d, v, 0.97, k)
            cap.append(dict(seed=s, width=k, bound=u, relaxed=r, protected=m))
    df = pd.DataFrame(cap)
    print((df - pd.read_csv(PRIOR / "capacity.csv")).abs().max())
    df.to_csv(E / "capacity.csv", index=False)


if __name__ == "__main__":
    run()
