"""Standard-library checks for the shipped evidence."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

D = Path("docs/mh_peira/conditional/theory")
E = D / "evidence"


def check(which):
    for line in (D / which).read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)


def rows(name):
    path = E / name
    with (gzip.open if name.endswith(".gz") else open)(path, "rt") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    check("SHA256SUMS")
    check("inputs.sha256")
    dev = [
        json.loads((E / n).read_text()) for n in ("device.json", "bridge_device.json")
    ]
    assert all(
        x["physical_gpu"] == 0 and x["cuda_uuid"] == dev[0]["cuda_uuid"] for x in dev
    )
    assert len(list((E / "weights").glob("*.npz"))) == 16
    assert len(rows("finite.csv")) == 16 * 3 * 2 * 4 * 5
    assert len(rows("learning.csv")) == 16 * 14 * 6
    assert len(rows("intervals.csv")) == 130
    assert len(rows("choices.csv.gz")) == 16 * 96 * 14 * 4
    vals = rows("curvature.csv")
    assert len(vals) == 5 and all(
        abs(float(r["predicted"]) - float(r["schur"])) < 1e-12 for r in vals
    )
    results = rows("angles.csv.gz")
    assert len(results) == 2201 * 20
    assert all(float(r["object"]) == 0 for r in results if float(r["init"]) == 0)
    assert (
        min(
            int(r["step"])
            for r in results
            if r["fit"] == "joint"
            and float(r["ratio"]) == 1.5
            and float(r["object"]) >= 0.99
        )
        == 578
    )
    print(
        "Verified theory release, GPU 0, 224 trained encoders and 86,016 action rows."
    )
