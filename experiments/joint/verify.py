"""Offline integrity and decision verification with the standard library."""

import csv, json, hashlib, math
from pathlib import Path

D = Path("docs/mh_peira/conditional/joint")
E = D / "evidence"


def verify():
    for f in (D / "inputs.sha256", D / "SHA256SUMS"):
        rows = f.read_text().splitlines()
        for r in rows:
            h, p = r.split("  ", 1)
            if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h:
                raise ValueError(p)
        print(f, len(rows), "verified")
    expected = {
        "steps": 112,
        "forecast": 128,
        "geometry": 768,
        "alignment": 128,
        "policy": 768,
        "ranks": 14336,
        "diagnostics": 384,
        "capacity": 32,
    }
    for key, n in expected.items():
        rows = list(csv.DictReader((E / (key + ".csv")).open()))
        assert len(rows) == n and {int(r["seed"]) for r in rows} == set(
            range(11200, 11216)
        )
    j = json.loads((E / "decision.json").read_text())
    assert j["geometry"] and not any(
        j[k] for k in ["optimizer", "forecast", "eligible"]
    )
    assert j["selected"] == 10 and j["guard"] <= 0.015 and j["external"] <= 0.03
    for f in E.glob("*device.json"):
        v = json.loads(f.read_text())
        assert (
            v["physical_gpu"] == 0
            and v["cuda_uuid"]
            == json.loads((E / "device.json").read_text())["cuda_uuid"]
        )
    import gzip

    table = {}
    with gzip.open(E / "choices.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            k = tuple(r[s] for s in ["seed", "panel", "model", "method"])
            table.setdefault(k, []).append(float(r["regret"]))
    for row in csv.DictReader((E / "policy.csv").open()):
        h = table[tuple(row[k] for k in ["seed", "panel", "model", "method"])]
        assert len(h) == 96 and math.isclose(
            sum(h) / 96, float(row["regret"]), abs_tol=1e-10
        )
    print(
        "All 73728 selected-action records accounted for. GPU receipts and disposition verified."
    )


if __name__ == "__main__":
    verify()
