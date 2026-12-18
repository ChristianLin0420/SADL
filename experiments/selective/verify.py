"""Offline release integrity and independent arithmetic checks, stdlib only."""

import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

D = Path("docs/mh_peira/conditional/selective")
E = D / "evidence"


def verify(path, root):
    entries = path.read_text().splitlines()
    for line in entries:
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    return len(entries)


def data(name):
    with (E / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def get(name):
    return json.loads((E / (name + ".json")).read_text())


def check():
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    print(verify(E / "server.sha256", E), "files match server")
    assert len((D / "SHA256SUMS").read_text().splitlines()) > 100
    print(verify(D / "SHA256SUMS", Path(".")), "release hashes checked")
    a, b = get("device")["device"], get("physical_device")
    assert (
        a["physical_gpu"] == b["physical_gpu"] == 0 and a["cuda_uuid"] == b["cuda_uuid"]
    )
    c = get("precision_device")
    assert c["physical_gpu"] == 0 and a["cuda_uuid"] == c["cuda_uuid"]
    assert len(data("precision")) == 64 and all(
        int(row[k]) == 0
        for row in data("precision")
        for k in ("base_swaps", "policy_swaps")
    )
    d = get("decision")
    gate = get("gate")
    assert gate == d["screen"] and gate["removal"]["low"] > 0 > gate["gain"]["low"]
    assert not gate["launch"] and d["decision"] == "stop"
    assert all(
        d[k] == 0
        for k in [
            "new_training_seeds",
            "confirmation",
            "visual",
            "prospective_donors",
            "trained_selective",
        ]
    )
    t = get("threshold")["threshold"]
    assert t == d["threshold"] == data("tuning")[0]["policy"] == "0.0"
    updates = defaultdict(dict)
    for r in data("updates"):
        if r["kind"] == "direct" and r["model"] == "C10":
            updates[r["seed"]][r["key"]] = float(r["obj_delta"])
    assert len(updates) == 16
    assert math.isclose(
        statistics.mean(v["selective"] - v["CPA"] for v in updates.values()),
        gate["gain"]["mean"],
        abs_tol=1e-12,
    )
    groups = defaultdict(list)

    def key(r):
        return r["panel"], r["seed"], r["model"]

    with gzip.open(E / "choices.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            groups[key(r)].append(r)
    assert len(groups) == 16 * 4 * 3
    hashes = {}
    count = 0
    for r in data("policy"):
        if r["policy"] != t:
            continue
        count += 1
        g = groups[key(r)]
        assert sorted(int(x["task"]) for x in g) == list(range(96))
        k = key(r)[:2]
        assert {x["bank"] for x in g} == {hashes.setdefault(k, g[0]["bank"])}

        def mean(col):
            return statistics.mean(float(x[col]) for x in g)

        for col, value in [
            ("regret", mean("regret")),
            ("movement", mean("movement")),
            ("change", mean("distance") - mean("base_distance")),
            ("success", statistics.mean(float(x["distance"]) <= 0.2 for x in g)),
            ("override", statistics.mean(x["choice"] != x["base"] for x in g)),
        ]:
            assert math.isclose(float(r[col]), value, abs_tol=1e-10), (k, col)
    assert count == 192
    print(count * 96, "action records checked across", len(hashes), "matched panels")
    assert len(list((E / "calibrators").glob("*.npz"))) == 64
    print("Verified failed screen and stop decision")


if __name__ == "__main__":
    check()
