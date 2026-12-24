"""Portable decision reproduction from all selected actions and simulator endpoints."""

from . import analysis
from .analysis import A, D, METHODS, METRICS, SEEDS, T, distances
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
import hashlib


def reconstruct():
    b = np.load(A / "endpoints.npz")
    y = b["outcomes"]
    d = distances(y, b["goal"][:, None])
    assert np.array_equal(y[..., 9], (d[..., 0] < 20) & (d[..., 1] < np.pi / 9))
    c = np.load(A / "choices.npz")
    data = dict(zip(map(tuple, c["columns"]), c["choices"].T.astype(int)))
    ss = np.repeat(list(SEEDS), T)
    t = np.tile(np.arange(T), 10)
    rows = []
    target = distances(b["initial"], b["goal"])[:, 3]
    for (m, h), idx in data.items():
        assert ((idx >= 32) == (h == "random")).all() and idx.max() < 64
        sl = slice(32, None) if h == "random" else slice(32)
        dist = d[t, idx]
        state = y[t, idx]
        ref = data.get((m, "native"), idx)
        base = y[t, ref, 9]
        rows.append(
            pd.DataFrame(
                dict(
                    method=m,
                    rule=h,
                    seed=ss,
                    task=t,
                    episode=c["episode"][t],
                    choice=idx,
                    success=state[:, 9],
                    regret=dist[:, 3] - d[t, sl, 3].min(1),
                    pusher=dist[:, 2],
                    block=dist[:, 3],
                    angle=dist[:, 1],
                    pose=(dist[:, 3] < 20) & (dist[:, 1] < np.pi / 9),
                    travel=state[:, 7],
                    possible=y[t, sl, 9].max(1),
                    lost=base > state[:, 9],
                    improved=base < state[:, 9],
                    target=target[t],
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def main():
    paths = (A / "remote.sha256").read_text().splitlines()
    count = 0
    for line in paths:
        key, name = line.split(maxsplit=1)
        if Path(name).is_file():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == key, name
            count += 1
    print(count, "locally available server hashes verified")
    df = reconstruct()
    assert len(df) == 69120
    cols = METRICS + ["possible", "block", "improved", "lost"]
    per = df.groupby(["method", "rule", "seed"])[cols].mean()
    expected = pd.read_csv(A / "seeds.csv").set_index(["method", "rule", "seed"])
    np.testing.assert_allclose(per, expected.loc[per.index, cols], atol=1e-10)
    with tempfile.TemporaryDirectory() as tmp:
        analysis.A = Path(tmp)
        try:
            analysis.contrasts(df)
            pd.testing.assert_frame_equal(
                pd.read_csv(A / "intervals.csv"),
                pd.read_csv(Path(tmp) / "intervals.csv"),
                rtol=1e-7,
                atol=1e-9,
            )
        finally:
            analysis.A = A
    print(
        "All 69,120 choices mapped to measured endpoints. 270 seed rows and 229 contrasts reproduced."
    )


if __name__ == "__main__":
    main()
