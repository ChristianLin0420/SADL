"""First conflicting pair by ID. Selection uses only the simulator utility matrix."""

from .cache import *

out = {}
for k in ["rotation", "translation"]:
    r = np.load(R / f"{k}.npz")
    y = np.load(J / f"{k}_truth.npz")["y"][..., 8]
    gap = y.max(2).mean(1) - y.mean(1).max(1)
    i = int(np.flatnonzero(gap > 0)[0])
    out[k] = np.concatenate([r["x"][i], r["aim"][i, None]], axis=0)
    out[k + "_index"] = i
    assert np.array_equal(r["x"][:], r["alt"][:]) is False
    print(k, i, np.mean(np.any(r["x"][:] != r["alt"][:], axis=(2, 3, 4))))
np.savez_compressed(J / "examples.npz", **out)
