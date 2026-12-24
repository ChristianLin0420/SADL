"""Exact forecast error decomposition in native squared goal distance."""

import os, numpy as np, pandas as pd
from pathlib import Path

B = Path(os.environ["RSP"])


def run(j):
    a = [np.load(B / f"featn{j}_{k}.npz") for k in range(57)]

    def cat(k):
        return np.concatenate([v[k] for v in a])

    ids = cat("ids")
    assert (np.diff(ids) == 3).all()
    test = ids < 256
    y = cat("y")[test, 0, :, -1].astype(float)
    g = cat("g")[test, None].astype(float)
    base = cat("p")[test, 0, :, -1].astype(float)
    u = cat("idx")[test].astype(int)
    contact = cat("contact")[test, 0].sum(-1)
    rows = []
    for m in "ABCDEG":
        if m == "A":
            p = base
        else:
            key = "D" if m == "E" else m
            z = np.load(B / f"delta{j}{key}.npz")
            p = base + z["nat"][test, 0, :, -1] * (float(z["alpha"]) if m == "E" else 1)
        e = p - y
        score = np.square(p - g).sum(2)
        oracle = np.square(y - g).sum(2)
        signed = 2 * (e * (y - g)).sum(2)
        norm = np.square(e).sum(2)
        np.testing.assert_allclose(score - oracle, signed + norm, atol=1e-8)
        for r, i in enumerate(ids[test]):
            for k in range(16):
                rows.append(
                    [
                        m,
                        i,
                        k,
                        int(k == u[r]),
                        contact[r, k],
                        score[r, k],
                        oracle[r, k],
                        signed[r, k],
                        norm[r, k],
                    ]
                )
    pd.DataFrame(
        rows,
        columns="method root action host contacts cost hindsight signed energy".split(),
    ).to_csv(B / f"cost{j}.csv.gz", index=False)


if __name__ == "__main__":
    for i in range(3):
        run(i)
