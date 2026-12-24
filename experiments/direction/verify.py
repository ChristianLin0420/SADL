"""Verify the released artifacts using only the standard library."""

import hashlib, csv, json, gzip
from pathlib import Path

D = Path("docs/mh_peira/conditional/direction")
E = D / "evidence"


def verify(p, root):
    for line in p.read_text().splitlines():
        d, f = line.split("  ", 1)
        if hashlib.sha256((root / f).read_bytes()).hexdigest() != d:
            raise ValueError(f)


def records(name):
    f = E / name
    with (gzip.open if name.endswith(".gz") else open)(f, "rt") as h:
        yield from csv.DictReader(h)


if __name__ == "__main__":
    for file in ("inputs.sha256", "SHA256SUMS"):
        verify(D / file, Path("."))
    verify(D / "remote.sha256", E)
    gpu = [json.loads(path.read_text()) for path in E.glob("*device.json")]
    assert len(gpu) == 5 and all(
        d["cuda_uuid"] == gpu[0]["cuda_uuid"] and d["physical_gpu"] == 0 for d in gpu
    )
    assert len(list((E / "weights").glob("*.npz"))) == 48
    assert sum(1 for r in records("learning.csv") if r["step"] == "800") == 576
    assert sum(1 for r in records("choices.csv.gz")) == 159744
    for name, n in [("controlled.csv.gz", 32256), ("pilot.csv", 10752)]:
        a = list(records(name))
        assert len(a) == n and max(float(r["orth_error"]) for r in a) < 1e-10
    assert max(float(r["grad"]) for r in records("hessian.csv")) < 1e-10
    print(
        "Verified GPU 0 receipts, population checks, 576 archive models and 159744 replay records."
    )
