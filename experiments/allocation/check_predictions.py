"""Independent numpy replay of latent predictions and content for critical methods."""

import numpy as np
import pandas as pd
from .design import E, read
from experiments.linear_dynamics.env import observation_mixing, generate, DynamicsConfig
from mh_peira_svreg.spectral_probes import heldout_r2


def main():
    root = E / "raw/scarce"
    methods = [
        "H1",
        "CheckCPA",
        "ExtraH1",
        "All",
        "CheckShuffle",
        "CheckResCPA",
        "DualTightCPA",
    ]
    weights = {m: dict(np.load(root / (m + ".npz"))) for m in methods}
    records = {m: read(root / (m + ".json"))["metrics"] for m in methods}
    rows = []
    for j, s in enumerate(read(root / "receipt.json")["seeds"]):
        fit, test = [
            generate(
                s + i * 1000000,
                12,
                129,
                radius=records["H1"][j]["radius"],
                mixing=observation_mixing(s),
                config=DynamicsConfig(burnin=256),
            )
            for i in [2, 3]
        ]
        for name in methods:
            w = {k: a[j].astype(float) for k, a in weights[name].items()}
            f = fit["observations"].reshape(-1, 32) @ w["encoder"].T
            u = test["observations"][:, :-5] @ w["encoder"].T
            for i in range(5):
                inputs = np.concatenate([u, test["actions"][:, i : i + 124]], axis=2)
                u = np.tanh(inputs @ w["first"].T + w["b1"]) @ w["second"].T + w["b2"]
            r = heldout_r2(
                f,
                fit["states"].reshape(-1, 8)[:, 2:4],
                u.reshape(-1, 3),
                test["states"][:, 5:, 2:4].reshape(-1, 2),
            )
            error = abs(r - records[name][j]["pred5"])
            assert error < 0.001, (s, name, error)
            rows.append(dict(seed=s, method=name, replay=r, error=error))
    out = pd.DataFrame(rows)
    out.to_csv(E / "prediction_replay.csv", index=False)
    print(out.error.max())


if __name__ == "__main__":
    main()
