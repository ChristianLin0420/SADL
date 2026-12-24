"""Offline archive integrity, constraints, split and aggregate checks."""

from pathlib import Path
import numpy as np, pandas as pd, sys, hashlib, json

H = Path("docs/mh_peira/conditional/escape")
W = Path(sys.argv[1])
bad = []
lines = (H / "manifest.sha256").read_text().splitlines()
for line in lines:
    h, name = line.split("  ", 1)
    p = W / name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
        bad.append(name)
print("Hash checks", len(lines), "differences", bad[:20], flush=True)
assert not bad
devices = {}
for path in W.glob("*.json"):
    item = json.loads(path.read_text())
    if "gpu" in item:
        devices.setdefault(item["gpu"], set()).add(item["uuid"])
assert len(devices) == 2 and len(set.union(*devices.values())) == 2
assert len(list((W / "blocks").glob("*.npz"))) == 480
for seed in range(3072, 3075):
    for k in range(2):
        tag = f"{seed}_{k}"
        f = np.load(W / "scores" / f"{tag}.npz")
        r = json.loads((W / "scores" / f"{tag}.json").read_text())
        h = f["cpa"].astype("d")
        M = f["M"]
        assert np.linalg.norm(h, ord="nuc") < 1.000001
        assert np.linalg.matrix_rank(h, tol=1e-6) <= 3
        assert abs(r["lower"] - (M * h).sum((1, 2)).min()) < 1e-8 and r["gap"] < 1e-6
        assert abs(f["P"].T @ f["N"] @ h).max() < 1e-5
        for split in ["val", "cert", "test"]:
            pack = np.load(W / "scores" / f"{tag}_{split}.npz")
            assert all(np.isfinite(z).all() for z in pack.values())
            assert abs(pack["delta"]).max() <= 1.00001
d = lambda k: pd.read_csv(H / (k + ".csv"))
assert len(d("trajectory")) == 920 and len(d("synthetic")) == 5600
assert d("native_index").episode.nunique() == 3072
assert len(d("live")) == 12 and len(d("official")) == 12
for k, u, v in [("live", "gain", "release"), ("official", "gained", "reference")]:
    t = d(k)
    assert (t.wins - t[v] == t[u] - t.lost).all()
assert (d("test_steps").preservation < 1e-5).all()
assert (
    len(d("probes")) == 2 * 3 * 7
    and (d("probes").groupby(["menu", "seed"]).method.nunique() == 7).all()
)
print("All checks passed.")
for g in [0, 1]:
    record = json.loads((W / f"proof{g}.json").read_text())
    assert (
        record["auto"] < 1e-12
        and record["fd"] < 1e-8
        and record["slack"] >= 0
        and record["opposing"] == 0
    )
    assert abs(record["hessian"] - record["theory"]) < 1e-10
    (H / f"proof{g}.json").write_text(json.dumps(record, indent=2) + "\n")
assert (
    not d("live")[["ref_mismatch", "action_mismatch", "same_action_mismatch"]]
    .to_numpy()
    .any()
)
print("Live replay and analytic comparisons passed.")
assert len(d("backbones")) == 72
assert len(lines) == 708
print("Historical backbone checks passed.")
