"""Post-decision audit. Same logged banks, policy choices and independent simulator draws."""

import numpy as np
import pandas as pd
import json
from .logged import E, OLD, MODELS
from experiments.use.env import sample, advance


def run():
    ft = dict(np.load(OLD / "scarce_11200.npz"))
    records = []
    for i, r in enumerate(ft["radius"]):
        s = 11200 + i
        U = ft["full0"][i]
        data = sample(s, "scarce", r, 124, 1024)
        M = data["mixing"]
        ix = np.arange(0, 128, 8)
        x = data["observations"][:, ix].reshape(-1, 32)
        start = data["states"][:, ix].reshape(-1, 8).astype(float)
        logged = data["actions"][:, ix[:, None] + np.arange(5)].reshape(-1, 5, 2)
        rng = np.random.default_rng(400000000 + 124 * 100000 + s)
        angle = rng.uniform(-np.pi, np.pi, len(x))
        d = 0.5 * np.c_[np.cos(angle), np.sin(angle)] @ U.T
        goal = x + d
        u = rng.standard_normal((len(x), 32, 5, 2))
        j = rng.integers(0, 32, len(x))
        idx = np.arange(len(x))
        u[idx, j] = logged
        # Diagnostic physical goal from the normalized object component of the logged offset.
        v = d @ M[:, 2:4]
        offset = 0.5 * v / np.linalg.norm(v, axis=1, keepdims=True)
        obj = start[:, 2:4] + offset
        noise = rng.normal(size=(5, len(x), 1, 8))
        sensor = 0.05 * rng.normal(size=(len(x), 1, 32))
        contact = np.linalg.norm(start[:, :2] - start[:, 2:4], axis=1) < r
        for model in MODELS:
            w = dict(np.load(E / "calibrators" / f"{s}_{model}.npz"))
            assert np.array_equal(w["audit_j"], j)
            np.testing.assert_allclose(
                w["audit_y"],
                np.linalg.norm(
                    (data["observations"][:, ix + 5].reshape(-1, 32) - goal) @ U, axis=1
                ),
            )
            base = w["audit_base"]
            threshold = float(
                json.loads((E / "threshold.json").read_text())["threshold"]
            )
            use = w["audit_ratio"] > threshold
            alt = np.where(use, w["audit_alt"], base)
            acts = u[idx[:, None], np.stack([base, alt], axis=1)]
            y = np.repeat(start[:, None], 2, axis=1)
            for t in range(5):
                y = advance(y, acts[:, :, t], r, noise[t], "scarce")

            def delta(res):
                d = np.linalg.norm(res, axis=-1)
                return d[:, 1] - d[:, 0]

            z = y @ M.T + sensor - goal[:, None]
            est = (
                np.where(use, w["audit_chosen_mu"], w["audit_base_mu"])
                - w["audit_base_mu"]
                + 32
                * ((j == alt).astype(int) - (j == base).astype(int))
                * (w["audit_y"] - w["audit_logged_mu"])
            )
            measures = dict(
                estimate=est,
                projected=delta(z @ U),
                noarm=delta(z @ (U - M[:, :2] @ (M[:, :2].T @ U))),
                nobackground=delta(z @ (U - M[:, 4:] @ (M[:, 4:].T @ U))),
                arm_fixed=delta(
                    (z - (y[:, :, :2] - start[:, None, :2]) @ M[:, :2].T) @ U
                ),
                axes=delta(z @ M[:, 2:4]),
                physical=delta(y[:, :, 2:4] - obj[:, None]),
                move=delta(y[:, :, :2] - start[:, None, :2]),
                component=delta(
                    (y[:, :, 2:4] - start[:, None, 2:4]) @ M[:, 2:4].T @ U
                    - (d @ U)[:, None]
                ),
            )
            for label, mask in [
                ("all", np.ones(len(j), bool)),
                ("contact", contact),
                ("free", ~contact),
            ]:
                records.append(
                    dict(
                        seed=s,
                        model=model,
                        group=label,
                        count=int(mask.sum()),
                        **{k: v[mask].mean() for k, v in measures.items()},
                    )
                )
    df = pd.DataFrame(records)
    df.to_csv(E / "bridge.csv", index=False)
    print(df.groupby(["model", "group"]).mean().round(5).to_string())


if __name__ == "__main__":
    run()
