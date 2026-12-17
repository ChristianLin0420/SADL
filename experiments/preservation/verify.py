"""Verify the hardware receipts and the prespecified decision from the raw records."""

from .report import ingest, effects, read, E
import numpy as np


def run():
    df = ingest()
    effects(df)
    for name in ("fresh", "archive"):
        v = df[df.case == name]
        assert (
            v[v.method.isin(["KeepCPA", "KeepH1", "KeepShuffle"])].violation.max() == 0
        )
        for old, new in (("CPA", "KeepCPA"), ("H1", "KeepH1")):
            path = E / "raw" / name
            np.testing.assert_array_equal(
                np.load(path / (old + ".npy")), np.load(path / (new + ".npy"))
            )
            assert (
                read(path / (old + ".json"))["metrics"]
                == read(path / (new + ".json"))["metrics"]
            )
    print(
        "Donor encoders and all endpoint metrics match between each aligned arm and its protected version."
    )


if __name__ == "__main__":
    run()
