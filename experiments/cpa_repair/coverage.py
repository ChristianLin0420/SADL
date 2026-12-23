from pathlib import Path
import numpy as np
import sys


def gather(w, limit):
    ds = [dict(np.load(f)) for f in sorted((w / "out").glob(f"g{limit}_*.npz"))]
    assert len(ds) == 15
    v = {k: np.concatenate([d[k] for d in ds]) for k in ds[0] if k != "mean_u"}
    for j in [0, 1]:
        ix = (v["te"] >= 1280) == j
        d = {k: t[ix] for k, t in v.items()}
        b = d["orig"]
        print(j, len(b), b.mean(), d["ref"].mean(), d["y"].max(1).mean())
        for k in [
            "full",
            "mean_end",
            "mean_oracle",
            "mean_win",
            "protect_win",
            "relaxed_win",
        ]:
            a = d[k]
            valid = (
                d[k.split("_")[0] + "_valid"] if k.endswith("win") else np.ones_like(a)
            )
            print(
                k,
                "win gain harm certified",
                int(a.sum()),
                (a > b).sum(),
                (a < b).sum(),
                ((a > b) & (valid > 0)).sum(),
                round(float((a - b).mean() * 100), 3),
            )


if __name__ == "__main__":
    gather(Path(sys.argv[1]), int(sys.argv[2]))
