"""Check complete rows, GPU receipts, fitted models and theoretical limits."""

from pathlib import Path
import json, numpy as np, pandas as pd
from .analysis import E


def verify():
    devices = []
    for f in E.rglob("*device.json"):
        item = json.loads(f.read_text())
        assert item["physical_gpu"] == 0
        devices.append(item["cuda_uuid"])
    assert len(devices) == 6 and len(set(devices)) == 1
    print("GPU 0 receipts:", len(devices), devices[0])
    n = 0
    for phase, N, g in [("pilot", 8, 5), ("dev", 16, 5), ("confirm", 64, 6)]:
        d = E / phase
        a = pd.read_csv(d / "choices.csv.gz")
        assert len(a) == N * 5 * g * 2 * 2 * 96
        assert (
            a.seed.nunique() == N
            and a.task.nunique() == 96
            and a.isna().sum().sum() == 0
        )
        assert a.choice.between(0, 31).all() and a.opposite.between(0, 31).all()
        assert (a.regret >= -1.0e-12).all() and (a.avoidable >= -1.0e-12).all()
        assert (a.avoidable <= a.regret + 1.0e-12).all()
        print(phase, len(a), "rows")
        for s in a.seed.unique():
            for k in ([3, 4, 6] if phase == "dev" else [4]):
                w = np.load(d / f"{k}_{s}.npz")
                assert w["encoder"].shape == (5, k, 32)
                assert np.isfinite(w["encoder"]).all()
                q = np.linalg.qr(w["encoder"][3].astype(float).T)[0]
                assert (
                    np.linalg.norm(w["teachers"][-1] @ (np.eye(32) - q @ q.T)) < 0.04001
                )
                n += 5
    print("transfer encoders", n)
    p = pd.read_csv(E / "posterior.csv")
    assert (
        len(p) == 64 * 3 * 2 * 12
        and p.error.max() < 1e-5
        and (p.integrated > p["bound"]).all()
    )
    a = pd.read_csv(E / "controlled.csv.gz")
    assert len(a) == len(p) * 7 and a.orth.max() < 1e-9
    assert pd.read_csv(E / "selector.csv").leakage.max() < 0.10000001
    t = pd.read_csv(E / "transverse.csv")
    assert t["grad"].max() < 1.0e-7 and (t[t.root == 0].minimum > 0).all()
    assert len(pd.read_csv(E / "intervals.csv")) == 212
    print("controlled endpoints", len(p), "and tilt roots", len(t), "verified")


if __name__ == "__main__":
    verify()
