"""Frozen encoder audit. All computations below are readouts, never training."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.linear_dynamics.env import DynamicsConfig, generate, observation_mixing
from mh_peira_svreg.spectral_probes import heldout_r2

E = Path("docs/mh_peira/conditional/preservation/evidence")
folder = E / "raw/scarce"


def run():
    files = sorted(folder.glob("*.npy"))
    weights = {p.stem: np.load(p) for p in files}
    metrics = {
        p.stem: json.loads(p.with_suffix(".json").read_text())["metrics"] for p in files
    }
    seeds = json.loads((folder / "receipt.json").read_text())["seeds"]
    assert len(files) == 12 and seeds == list(range(5500, 5540))
    rows = []
    for i, seed in enumerate(seeds):
        radius = metrics["H1"][i]["radius"]

        def sample(offset, n):
            d = generate(
                seed + offset,
                n,
                129,
                radius=radius,
                config=DynamicsConfig(burnin=256),
                mixing=observation_mixing(seed),
            )
            return d["observations"].reshape(-1, 32), d["states"].reshape(-1, 8)

        f, y = sample(2000000, 12)
        archived, u = sample(3000000, 12)
        x, v = sample(12000000, 256)
        c = np.corrcoef(v[:, :4].T)
        t = np.linspace(0, 4, 4001)
        w = np.sqrt(np.stack([t, t, np.ones_like(t), np.ones_like(t)], -1))
        bound = (
            np.linalg.eigvalsh(c[None] * w[:, :, None] * w[:, None, :])[:, 1:].sum(1)
            / 2
        )
        for name, enc in weights.items():
            W = enc[i].T
            a, b, z = f @ W, archived @ W, x @ W
            row = dict(
                seed=seed, method=name, radius=radius, condition=np.linalg.cond(W)
            )
            for key, j in [("arm", 0), ("obj", 2)]:

                def score(test, target, ridge=1e-3):
                    return heldout_r2(
                        a, y[:, j : j + 2], test, target[:, j : j + 2], ridge
                    )

                row["replay_" + key] = abs(score(b, u) - metrics[name][i][key])
                row[key] = score(z, v)
                row[key + "_ridge1"] = score(z, v, 1.0)
            row["slack"] = np.min(bound - t * row["arm"] - row["obj"])
            row["joint"] = int(min(row["obj"], row["arm"]) >= 0.7)
            assert row["slack"] >= -1e-7
            rows.append(row)
    out = pd.DataFrame(rows)
    print(out.filter(like="replay_").max())
    assert out.filter(like="replay_").max().max() < 0.001
    print(
        out.groupby("method")[["obj", "arm", "joint", "obj_ridge1", "condition"]].mean()
    )
    out.to_csv(E / "independent.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    run()
