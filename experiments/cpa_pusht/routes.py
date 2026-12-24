"""Paired independent translations. Readouts never inform learning or action choice."""

from .data import *
from .score import METHODS
from experiments.pusht_extension.stimuli import scenes
import pandas as pd
from sklearn.metrics import roc_auc_score


def run():
    start("routes")
    data = np.load(R / "data.npz")
    raw = scenes()
    frames = np.vstack([raw[key][0] for key in ["agent", "block"]]).reshape(
        -1, 8, 224, 224, 3
    )
    dump(
        D / "scene_input.json",
        dict(shape=frames.shape, sha=hashlib.sha256(frames.tobytes()).hexdigest()),
    )
    labels = data["state"][512:768, :, :4].reshape(-1, 4)
    for key in METHODS:
        for s in SEEDS:
            tag = f"{s}_{key}"
            path = D / f"route_{tag}.csv"
            if path.exists():
                continue
            while not (D / f"scores_{tag}.npz").exists():
                time.sleep(2)
            z = np.load(R / (tag + ".npy")).astype(float)
            x = z[512:768].reshape(-1, 192)
            sd = x.std(0).clip(1.0e-7)
            t = (x - x.mean(0)) / sd
            w = (
                np.linalg.solve(t.T @ t + np.eye(192), t.T @ (labels - labels.mean(0)))
                / sd[:, None]
            )
            zz = extract(model(s, key), frames).astype(float).reshape(2, 24, 41, -1)
            values = []
            for i, factor in enumerate(["agent", "block"]):
                actual = raw[factor][1][:, :, i * 2 : i * 2 + 2]
                y = actual - actual[:, :1]
                change = zz[i] - zz[i, :, :1]
                pred = change @ w
                err = pred[:, :, i * 2 : i * 2 + 2] - y
                spill = pred[:, :, (1 - i) * 2 : (1 - i) * 2 + 2]
                mag = lambda x: np.linalg.norm(x, axis=(1, 2))
                values.append(
                    pd.DataFrame(
                        dict(
                            method=key,
                            seed=s,
                            factor=factor,
                            scene=np.arange(24),
                            error=mag(err) / mag(y),
                            cross=mag(spill) / mag(y),
                            slope=(pred[:, :, i * 2 : i * 2 + 2] * y).sum((1, 2))
                            / mag(y) ** 2,
                            flat=mag(change) == 0,
                            spread=mag(change)
                            / (
                                np.linalg.norm(x - x.mean(0), axis=1).mean()
                                * np.sqrt(41)
                            ),
                        )
                    )
                )
            pd.concat(values).to_csv(path, index=False)
            print(tag, flush=True)


if __name__ == "__main__":
    run()
