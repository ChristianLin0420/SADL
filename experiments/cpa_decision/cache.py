"""Verify prior exports and encode the three context views and one goal."""

from .tasks import D, R, N, C, T
import numpy as np
import time
from experiments.cpa_pusht.data import (
    SEEDS,
    F,
    R as OLD,
    P,
    D as PREV,
    sha,
    model,
    extract,
    dump,
    receipt,
)


def main():
    device = receipt()
    checks = {}
    for k, r in F.items():
        checks[k] = sha(P / k / "exports/pusht/weights_epoch_1.pt")
        assert checks[k] == r["weights"]
    import json

    for seed in SEEDS:
        for key in ["H1", "spectral", "CPA"]:
            tag = f"{seed}_{key}"
            checks[tag] = sha(OLD / (tag + ".pt"))
            assert (
                checks[tag] == json.loads((PREV / (tag + ".json")).read_text())["sha"]
            )
    dump(D / "weights.json", dict(device=device, hashes=checks))
    print("verified", len(checks), flush=True)
    while not (D / "test.npz").exists():
        time.sleep(3)
    frames = np.stack([np.load(R / f"frame{i}.npy") for i in range(N + C + T)])
    frames = frames.reshape(-1, 8, 224, 224, 3)
    for seed in SEEDS:
        for key in ["A", "E", "H1", "spectral", "CPA"]:
            net = model(seed, key)
            z = extract(net, frames).reshape(-1, 4, 192)
            assert len(z) == N + C + T
            np.save(R / f"{seed}_{key}.npy", z)
            print(seed, key, flush=True)


if __name__ == "__main__":
    main()
