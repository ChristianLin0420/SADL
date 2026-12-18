"""Offline audit for the published synthetic bundle, from the repository root."""

from hashlib import sha256
from pathlib import Path
import json
from .eval import ROOT as E
from .report import load
import pandas as pd


def hashes(p, root):
    for line in (E / p).read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        f = root / name
        assert sha256(f.read_bytes()).hexdigest() == digest, f


def check():
    hashes("replay.sha256", Path("."))
    hashes("pilot.sha256", E)
    hashes("run.sha256", E)
    old = dict(
        line.split(maxsplit=1)[::-1]
        for line in (E / "frozen.sha256").read_text().splitlines()
    )
    new = dict(
        line.split(maxsplit=1)[::-1]
        for line in (E / "replay.sha256").read_text().splitlines()
    )
    assert {x for x in old if new[x] != old[x]} == {
        "experiments/response/eval.py",
        "experiments/response/confirm.sh",
    }
    r = load(E / "decision.json")
    assert r["passed"] == all(r["rules"].values())
    devices = []
    for path in (E / "raw").glob("*/*/receipt.json"):
        d = load(path)
        devices.append(d["device"])
        t = pd.read_csv(E / (d["phase"] + "_" + d["case"] + ".csv"))
        assert set(t.method) == set(d["methods"])
        for m, y in t.groupby("method"):
            assert list(y.seed) == d["seeds"] and y.obj.notna().all()
            assert load(path.parent / (m + ".json"))["start"] == d["initial"]
    assert len(devices) == 9
    devices.append(load(E / "localization.json")["device"])
    assert all(q["physical_gpu"] == 0 for q in devices)
    assert len(set(q["cuda_uuid"] for q in devices)) == 1
    assert "Identical_tables" in (E / "replay.log").read_text()
    print(
        "Verified source hashes, raw evidence, device receipts, seed IDs and common starts."
    )
    print(json.dumps({k: v for k, v in r.items() if k != "rules"}))


if __name__ == "__main__":
    check()
