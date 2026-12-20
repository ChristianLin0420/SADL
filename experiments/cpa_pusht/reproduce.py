"""Recompute primary comparisons without modifying the published evidence."""

import os
import shutil
import tempfile
from pathlib import Path
import pandas as pd
from . import analysis, coverage, diagnostics, verify


def main():
    root = Path.cwd()
    study = analysis.D.parent
    verify.run()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(study / "evidence", work / study / "evidence")
        (work / study / "figures").mkdir()
        try:
            os.chdir(work)
            analysis.intervals(*analysis.summary())
            diagnostics.main()
            coverage.main()
            names = ["per_seed", "summary", "intervals", "components", "activity",
                     "by_coverage", "by_motion", "representations", "masks", "training"]
            files = [analysis.D / (name + ".csv") for name in names]
            files.extend([study / "coverage.csv", analysis.D / "decisions.csv.gz"])
            for path in files:
                expected = pd.read_csv(root / path)
                actual = pd.read_csv(path)
                pd.testing.assert_frame_equal(actual, expected, rtol=1e-7, atol=1e-9)
            print(f"{len(files)} archived tables reproduced including crossed intervals")
        finally:
            os.chdir(root)


if __name__ == "__main__":
    main()
