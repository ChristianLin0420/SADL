"""Check the historical evidence using only Python's standard library."""

from pathlib import Path
from hashlib import sha256
import csv
import json

E = Path("docs/mh_peira/conditional/use/evidence")


def read(p):
    return json.loads(p.read_text())


def verify():
    rows = (E / "raw.sha256").read_text().splitlines()
    for row in rows:
        digest, name = row.split(maxsplit=1)
        assert sha256((E / name).read_bytes()).hexdigest() == digest, name
    count = 0
    devices = set()
    for p in (E / "models").glob("*/receipt.json"):
        d = read(p)
        assert d["device"]["physical_gpu"] == 0
        devices.add(d["device"]["cuda_uuid"])
        assert all(s < 11400 for s in d["seeds"])
        names = [name for group in d["groups"] for name, *_ in group]
        with (E / (p.parent.name + "_results.csv")).open() as f:
            data = list(csv.DictReader(f))
        assert len(data) == len(names) * len(d["seeds"])
        for name in names:
            assert [int(q["seed"]) for q in data if q["method"] == name] == d["seeds"]
            assert read(p.parent / (name + ".json"))["initial"] == d["initial"]
        if d["phase"] == "recovery":
            assert (
                read(E / "donors.json")["digest"] == d["bank"] and len(d["seeds"]) == 68
            )
        count += len(data)
    decision = read(E / "decision.json")
    assert len(devices) == 1 and count == decision["evaluated"] == 2692
    assert decision["fresh_confirmation_runs"] == 0 and not any(
        decision["eligible"].values()
    )
    print(
        f"{len(rows)} hashes matched. {count} complete continuations. One physical GPU (0). No confirmation."
    )


if __name__ == "__main__":
    verify()
