"""Verify portable evidence and replay tables without access to the GPU server."""

from . import analysis
from pathlib import Path
import hashlib, tempfile
import pandas as pd


def main():
    d = analysis.D
    local = 0
    for line in (d / "remote.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        path = Path(path)
        if path.parent == d or path.parent == Path("experiments/cpa_timing"):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
            local += 1
    print(local, "training receipts, decision files and source files verified")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for f in list(d.glob("*.json")) + list(d.glob("*.npz")):
            (t / f.name).symlink_to(f.resolve())
        analysis.D = t
        analysis.main()
        for p in sorted(t.glob("*.csv")):
            pd.testing.assert_frame_equal(
                pd.read_csv(p),
                pd.read_csv(d / p.name),
                rtol=1e-7,
                atol=1e-10,
                check_exact=False,
            )
        print(
            "All", len(list(t.glob("*.csv"))), "decision and diagnostic tables replayed"
        )
        analysis.D = d


if __name__ == "__main__":
    main()
