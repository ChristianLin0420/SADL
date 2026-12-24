"""Read-only integrity and arithmetic replay. Use Python without -O."""

from pathlib import Path
import math, csv, hashlib, statistics, json, gzip
from collections import defaultdict

D = Path("docs/mh_peira/conditional/isolation")
E = D / "evidence"


def check(path, root):
    lines = path.read_text().splitlines()
    for line in lines:
        h, name = line.split(maxsplit=1)
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == h, name
    return len(lines)


def rows(k):
    with (E / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def data(k):
    return json.loads((E / (k + ".json")).read_text())


def verify():
    if not __debug__:
        raise ValueError("Keep assertions enabled")
    assert check(E / "server.sha256", E) == 46
    count = check(D / "SHA256SUMS", Path("."))
    assert count > 80
    print(count, "release files checked including 46 server files")
    d = data("decision")
    g = data("gate")
    assert g["identification"]["passed"] and not g["train"] and g["extra"]["low"] < 0
    assert d["decision"] == "stop" and not any(
        d[k] for k in ["visual", "fresh_training", "confirmation"]
    )
    a, b = [data("archive/" + k)["device"] for k in ("gpu", "eval_gpu")]
    assert (
        a["cuda_uuid"] == b["cuda_uuid"] and a["physical_gpu"] == b["physical_gpu"] == 0
    )
    u = defaultdict(dict)
    for r in rows("updates"):
        if r["model"] == "C10":
            u[r["seed"]][r["method"]] = float(r["change"])
    assert len(u) == 16 and math.isclose(
        statistics.mean(r["new"] - r["base"] for r in u.values()),
        g["extra"]["mean"],
        abs_tol=1e-12,
    )
    assert len(rows("archive/forecast")) == 192

    def key(r):
        return tuple(r[k] for k in ("seed", "panel", "model", "method"))

    records = defaultdict(list)
    with gzip.open(E / "archive/actions.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            records[key(r)].append(r)
    assert len(records) == 576
    hashes = {}
    for r in rows("archive/policy"):
        if r["method"] not in ("mix", "whole", "short"):
            continue
        k = key(r)
        v = records.pop(k)
        assert sorted(int(x["task"]) for x in v) == list(range(96))
        assert {x["bank"] for x in v} == {hashes.setdefault(k[:2], v[0]["bank"])}
        for name, calc in dict(
            regret=lambda a: float(a["regret"]),
            success=lambda a: float(a["distance"]) <= 0.2,
            delta=lambda a: float(a["distance"]) - float(a["baseline"]),
            movement=lambda a: float(a["movement"]),
            coverage=lambda a: a["covered"] == "True",
            available=lambda a: a["available"] == "True",
        ).items():
            assert abs(statistics.mean(calc(z) for z in v) - float(r[name])) < 1e-10, (
                k,
                name,
            )
    assert not records and len(hashes) == 48
    print(
        "55,296 task-policy records across 48 shared banks verified, physical GPU 0. No new encoders."
    )


if __name__ == "__main__":
    verify()
