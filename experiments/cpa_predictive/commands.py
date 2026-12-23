"""Independent CPU reconstruction of the fresh-risk contrast by command and offset."""

import sys, json
from pathlib import Path
import numpy as np
from .verify import O, save


def inputs(root, tag, n):
    panels = [np.load(root / f"bank_{tag}_{i}.npz") for i in range(0, n, 128)]
    y = (
        np.concatenate([p["Y"] for p in panels])
        .transpose(0, 2, 1, 3, 4, 5)
        .reshape(n * 2, 2, 16, 2, 448)[..., :192]
        .astype("d")
    )
    a = np.concatenate([p["commands"] for p in panels])
    assert len(np.unique(np.concatenate([p["id"] for p in panels]))) == n
    return (y - y.mean(2, keepdims=True)).reshape(n * 2, 2, -1), np.linalg.norm(
        a, axis=-1
    ).sum(-1).mean((0, 1))


def run(root):
    y, scale = inputs(root, "fit", 1024)
    z, _ = inputs(root, "fresh", 512)
    rows = []
    for seed in range(7540, 7544):
        n = f"{seed}_101"
        p = np.load(O / f"proposal_{n}.npz")
        g, h = [
            np.load(root / f"pc{n}_{tag}.npy").astype("d") for tag in ["fit", "fresh"]
        ]
        norm = json.loads((O / f"{n}_main.json").read_text())["norm"][1]
        old = int(p["donor"])

        def pred(x, delta):
            return np.column_stack(
                [
                    np.ones(len(x)),
                    np.delete(x[:, :192], old, axis=1),
                    x[:, old] + x @ delta,
                ]
            )

        risk = []
        for d in [np.zeros(g.shape[1]), p["delta"][0]]:
            a, b = pred(g, d), pred(h, d)
            f = b @ np.linalg.solve(a.T @ a, a.T @ y.mean(1))
            risk.append(
                ((z[:, 0] - f) * (z[:, 1] - f)).reshape(len(z), 16, 2, -1).sum(-1)
                / norm
            )
        # The context prediction is a linear function in both retained spans.
        diff = risk[0] - risk[1]
        ref = np.load(O / f"risk_{n}_main.npz")["risk"][1]
        np.testing.assert_allclose(
            diff.sum((1, 2)).reshape(-1, 2).mean(1), ref[0] - ref[1], atol=1e-7, rtol=0
        )
        for j in range(16):
            for i, step in enumerate([12, 25]):
                rows.append(
                    dict(
                        seed=seed,
                        command=j,
                        length=scale[j],
                        group="short" if scale[j] < np.median(scale) else "long",
                        step=step,
                        delta=diff[:, j, i].mean(),
                    )
                )
    save("commands", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
