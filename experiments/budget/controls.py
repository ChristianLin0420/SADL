"""Replay archived controls including shifted histories in an isolated folder."""

import tempfile
import pandas as pd
from pathlib import Path
from .common import E, PRIOR
from experiments.joint import geometry


def run():
    with tempfile.TemporaryDirectory() as tmp:
        geometry.E = Path(tmp)
        try:
            geometry.run()
            idx = ["seed", "case", "method"]
            a, b = [
                pd.read_csv(p / "geometry.csv").set_index(idx).sort_index()
                for p in (geometry.E, PRIOR)
            ]
            assert a.index.equals(b.index)
            delta = (a - b).abs().groupby(["case", "method"]).max()
            delta.to_csv(E / "control_error.csv")
            print("Maximum absolute deviation per column", delta.max())
        finally:
            geometry.E = PRIOR


if __name__ == "__main__":
    run()
