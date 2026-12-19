"""Offline receipt, integrity, pairing and decision checks. Run from release root."""

from pathlib import Path
import csv, gzip, hashlib, json, math, zipfile
from collections import defaultdict

root = Path("docs/mh_peira/conditional/budget")
E = root / "evidence"


def items(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def run():
    for p in (root / "inputs.sha256", root / "SHA256SUMS"):
        for line in p.read_text().splitlines():
            digest, filename = line.split("  ", 1)
            assert (
                hashlib.sha256(Path(filename).read_bytes()).hexdigest() == digest
            ), filename
    seeds = set(range(11200, 11216))
    for name, count in dict(
        replay=112,
        geometry=1056,
        capacity=32,
        grid=784,
        steps=112,
        angles=176,
        paired=16,
        calibration=64,
    ).items():
        a = list(items(E / (name + ".csv")))
        assert len(a) == count and {int(x["seed"]) for x in a} == seeds, name
    assert max(float(x["gap"]) for x in items(E / "grid.csv")) < 1e-4
    uuids = set()
    total = 0
    common = {}
    for branch, n in [("old", 12), ("new", 9)]:
        d = E / branch
        for filename in ["forecast_device", "policy_device"]:
            a = json.loads((d / (filename + ".json")).read_text())
            uuids.add(a["cuda_uuid"])
            assert a["physical_gpu"] == 0
        assert {int(p.stem) for p in (d / "heads").glob("*.npz")} == seeds
        for p in (d / "heads").glob("*.npz"):
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None and "W2.npy" in z.namelist()
        groups = defaultdict(dict)

        def key(r):
            return tuple(r[k] for k in ("seed", "model", "panel", "method"))

        for r in items(d / "choices.csv.gz"):
            total += 1
            ident = key(r)
            task = int(r["task"])
            assert task not in groups[ident]
            assert all(0 <= int(r[x]) < 32 for x in ("action", "opposite"))
            assert float(r["regret"]) >= -1e-9
            assert (float(r["distance"]) <= 0.2) == (r["success"] == "True")
            groups[ident][task] = (
                float(r["regret"]),
                float(r["arm"]),
                float(r["success"] == "True"),
            )
            if ident[-1] in ("whole", "filter", "physical"):
                pair = ident + (task,)
                val = r["action"], r["opposite"], r["reference"], float(r["distance"])
                if branch == "old":
                    common[pair] = val
                else:
                    assert common[pair] == val
        assert len(groups) == 64 * n
        for r in items(d / "policy.csv"):
            values = groups.pop(key(r))
            assert set(values) == set(range(96))
            for name, col in zip(
                ("regret", "movement", "success"), zip(*values.values())
            ):
                assert math.isclose(sum(col) / 96, float(r[name]), abs_tol=1e-9)
        assert not groups
    assert len(uuids) == 1 and total == 129024
    steps = [r for r in items(E / "steps.csv") if r["method"] == "program"]
    dec = json.loads((E / "decision.json").read_text())
    assert dec["selected"] == sum(r["chosen"] == "True" for r in steps) == 9
    assert not any(dec[k] for k in ["eligible", "geometry", "encoder", "forecast"])
    assert (
        max(float(r["guard"]) for r in steps) <= 0.015
        and max(float(r["external"]) for r in steps) <= 0.03
    )
    print(
        "Verified",
        total,
        "paired-goal rows and 32 weight archives. All receipts match GPU 0.",
        uuids,
    )


if __name__ == "__main__":
    run()
