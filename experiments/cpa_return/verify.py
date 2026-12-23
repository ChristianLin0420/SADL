"""Check backup integrity, intervention data and independent identities for this run."""

import numpy as np, hashlib, sys, csv, json
from pathlib import Path

W = Path(sys.argv[1])
H = Path("docs/mh_peira/conditional/return")
bad = []
lines = (H / "snapshot.sha256").read_text().splitlines()
for line in lines:
    h, name = line.split("  ", 1)
    f = W / name
    if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != h:
        bad.append(name)
print(len(lines), "files checked, differences", bad[:15], flush=True)
assert not bad
devices = {}
for file in W.glob("*.json"):
    d = json.loads(file.read_text())
    if "gpu" in d:
        devices.setdefault(d["gpu"], set()).add(d["uuid"])
assert (
    set(devices) == {0, 1}
    and len(set.union(*devices.values())) == 2
    and all(len(s) == 1 for s in devices.values())
)
d = dict(np.load(H / "decisions.npz"))
assert d["truth"].shape == (3, 812, 8)
assert len(set(d["index"][300:, 0])) == 512
for i, j in enumerate([*range(97000, 97768), *range(99000, 99256)]):
    with np.load(W / f"roots/{j}.npz") as f:
        assert np.array_equal(f["hit"].any(-1), d["q"][i])
        assert f["a"].shape == (16, 25, 2)
        assert np.allclose(f["x"][0, :2], f["x"][1, :2])
for a in d:
    if a.endswith("_s"):
        s = d[a]
        q = d["q"][None, 768:]
        e = s - q
        b = np.ptp(e[:, :, 1] - e[:, :, 0], axis=-1) / 2
        A = np.ptp(e.mean(2), axis=-1)
        assert (np.ptp(e, axis=3).max(2) <= A + b + 1e-5).all()
        assert np.isfinite(s).all()
assert np.array_equal(d["smooth_s"], d["mse_s"])


def read(name):
    return list(csv.DictReader((H / f"{name}.csv").open()))


for f, n in [
    ("official", 36),
    ("slots", 3600),
    ("synthetic", 896),
    ("scores", 378),
    ("mechanism", 51),
    ("repeat", 64),
    ("endpoint", 6),
]:
    assert len(read(f)) == n, (f, len(read(f)))
for r in read("official"):
    assert int(r["success"]) - int(r["release"]) == int(r["gain"]) - int(r["lost"])
assert all(
    float(r["end_max"]) == int(r["disagree"]) == int(r["time_mismatch"]) == 0
    for r in read("repeat")
)
print(
    "Verified 1024 common banks, 64 repeated banks, 51 models, 896 synthetic fits and 3600 online decisions."
)
assert len(read("learned")) == 60
for row in read("learned"):
    assert int(row["ref_mismatch"]) == 0
    assert (
        abs(
            (float(row["success"]) - float(row["ref"])) * 512
            - (int(row["gained"]) - int(row["lost"]))
        )
        < 1e-4
    )
print("Verified 8192 learned proposals and matching reference outcomes.")
