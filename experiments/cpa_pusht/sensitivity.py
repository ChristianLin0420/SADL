"""Supplementary influence diagnostics. No endpoint or episode deletion in main results."""

from .data import *
from .score import METHODS
import pandas as pd


def main():
    a = np.load(R / "data.npz")

    def labels(x):
        y = x.reshape(-1, 7)
        return np.c_[y[:, :4], np.sin(y[:, 4]), np.cos(y[:, 4])]

    y = labels(a["state"][512:768])
    t = labels(a["state"][1280:])
    rows = []
    compare = []
    for s in SEEDS:

        def weights(k):
            return torch.load(R / f"{s}_{k}.pt", map_location="cpu", weights_only=True)

        w, v = weights("H1"), weights("CPA")
        compare.append(
            dict(
                seed=s,
                tensors=len(w),
                changed=sum(not torch.equal(x, v[k]) for k, x in w.items()),
            )
        )
        for k in METHODS:
            z = np.load(R / f"{s}_{k}.npy").astype(float)
            train = z[512:768].reshape(-1, 192)
            test = z[1280:].reshape(-1, 192)
            scale = train.std(0).clip(1e-7)
            x = (train - train.mean(0)) / scale
            b = (test - train.mean(0)) / scale
            for reg in [0.001, 1.0, 100.0]:
                pred = b @ np.linalg.solve(
                    x.T @ x + reg * np.eye(192), x.T @ (y - y.mean(0))
                ) + y.mean(0)
                for name, sl in [
                    ("pusher", slice(0, 2)),
                    ("block", slice(2, 4)),
                    ("orientation", slice(4, 6)),
                ]:
                    err = (
                        ((pred[:, sl] - t[:, sl]) ** 2 / t[:, sl].var(0))
                        .mean(1)
                        .reshape(256, 8)
                        .mean(1)
                    )
                    rows.append(
                        dict(
                            seed=s,
                            method=k,
                            ridge=reg,
                            readout=name,
                            r2=1 - err.mean(),
                            worst=int(a["ids"][1280 + np.argmax(err)]),
                            largest_share=err.max() / err.sum(),
                            test_max_z=np.abs(b).max(),
                            train_max_z=np.abs(x).max(),
                        )
                    )
    pd.DataFrame(rows).to_csv(D / "sensitivity.csv", index=False)
    pd.DataFrame(compare).to_csv(D / "weights_check.csv", index=False)


if __name__ == "__main__":
    main()
