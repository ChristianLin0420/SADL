"""Offline integrity, completeness, decision and isolation checks, standard library only."""

import csv, json, hashlib, gzip, math
from pathlib import Path

E = Path("docs/mh_peira/conditional/rank/evidence")


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with gzip.open(p, "rt") if p.suffix == ".gz" else p.open() as handle:
        return list(csv.DictReader(handle))


def main():
    manifest = (E / "checksums.sha256").read_text().splitlines()
    for record in manifest:
        expected, key = record.split(maxsplit=1)
        assert hashlib.sha256(Path(key).read_bytes()).hexdigest() == expected, key
    n = 0
    ids = set()
    start = None
    cohorts = list((E / "models").iterdir())
    assert len(cohorts) == 9
    for path in cohorts + [None]:
        if path:
            receipt = read(path / "receipt.json")
            tag = path.name
            methods = [m[0] for g in receipt["groups"] for m in g]
            assert receipt["seeds"] == list(range(11200, 11216))
            if tag.startswith("scarce"):
                start = start or receipt["initial"]
                assert start == receipt["initial"]
                assert (E / (tag + "_banks.csv")).read_bytes() == (
                    E / "scarce_11200_dev_banks.csv"
                ).read_bytes()
            for m in methods:
                meta = read(path / (m + ".json"))
                assert (
                    meta["initial"] == receipt["initial"] and len(meta["metrics"]) == 16
                )
                assert (path / (m + ".npz")).is_file()
                assert meta["steps"] == 450 or tag.endswith("clock")
        else:
            receipt = read(E / "frozen.json")
            tag = "frozen"
            methods = ["C10S", "H10S", "C10D", "H10D"]
            assert receipt["seeds"] == list(range(11000, 11016))
            assert (E / "frozen_banks.csv").read_bytes() == (
                E / "hashes11000.csv"
            ).read_bytes()
        assert receipt["device"]["physical_gpu"] == 0
        ids.add(receipt["device"]["cuda_uuid"])
        data = rows(E / (tag + ".csv"))
        goals = rows(E / (tag + "_goals.csv.gz"))
        assert len(goals) == 16 * 96 and len(data) == 16 * len(methods)
        for m in methods:
            sub = [r for r in data if r["method"] == m]
            assert [int(r["seed"]) for r in sub] == receipt["seeds"]
            for i, r in enumerate(sub):
                g = goals[96 * i : 96 * (i + 1)]
                assert all(
                    a["seed"] == r["seed"] and int(a[m + "_action"]) in range(32)
                    for a in g
                )
                assert math.isclose(
                    float(r["regret"]),
                    sum(float(a[m + "_regret"]) for a in g) / 96,
                    abs_tol=1e-10,
                )
                assert (
                    abs(float(r["paired"]) - float(r["cost"]) + float(r["credit"]))
                    < 1e-10
                )
                if r["active"] == "False":
                    assert abs(float(r["regret"]) - float(r["raw"])) < 1e-10
        n += len(data)
    assert len(ids) == 1 and n == 800
    d = read(E / "decision.json")
    assert read(E / "screen.json")["passed"] and not d["passed"]
    assert not any(d[k] for k in ("calibration", "confirmation", "visual"))
    print(
        len(manifest),
        "hashes verified.",
        n,
        "model-seed fits, GPU 0 only.",
        ids.pop(),
        "Development stopped.",
    )


if __name__ == "__main__":
    main()
