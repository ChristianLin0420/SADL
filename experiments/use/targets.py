from .env import sample, radius_for
from mh_peira_svreg.shared_target import Targets
from pathlib import Path
import numpy as np
import pandas as pd
import sys

ROOT = Path("docs/mh_peira/conditional/use/evidence")


def make(s, case, radius=None):
    if radius is None:
        radius = radius_for(s, case)
    base = sample(s, case, radius, 80, 64)
    tr = Targets(base, s)
    M = base["mixing"]
    r = dict(seed=s, case=case, radius=radius)
    out = {}
    for fold_index in range(2):
        fold = sample(s, case, radius, 81 + fold_index, 256)
        z = tr.estimate(fold)
        for k in ("overlap", "lam", "cutoff", "ok"):
            r[k + str(fold_index)] = z[k]
        for k in ("full", "single", "shifted"):
            out[k + str(fold_index)] = z[k]
            r[k + str(fold_index)] = np.linalg.norm(z[k].T @ M[:, 2:4]) ** 2 / 2
        x = fold["observations"].reshape(-1, 32).astype(float)
        out["cov" + str(fold_index)] = np.cov(x.T, bias=True)
    r["active"] = int(r["ok0"] and r["ok1"])
    r["agreement"] = np.linalg.norm(out["full0"].T @ out["full1"]) ** 2 / 2
    out.update(active=r["active"], radius=radius, U=tr.U, mean=tr.C)
    for h, c in tr.coefs.items():
        out["b" + str(h)] = tr.U @ (np.eye(8) + c[:8]) @ tr.U.T
    return r, out


def run(case, first, n):
    dst = ROOT / f"{case}_{first}"
    rows, outputs = zip(*(make(s, case) for s in range(first, first + n)))
    np.savez_compressed(
        str(dst) + ".npz", **{k: np.stack([z[k] for z in outputs]) for k in outputs[0]}
    )
    df = pd.DataFrame(rows)
    df.to_csv(str(dst) + ".csv", index=False)
    print(
        case,
        first,
        df[["overlap0", "agreement", "full0", "single0", "active"]]
        .mean()
        .round(4)
        .to_dict(),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
