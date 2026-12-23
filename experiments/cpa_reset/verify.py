"""Run after the last observer finishes. Audit the live archive before release."""

from .cache import T
from pathlib import Path
import csv, json, hashlib, numpy as np, re


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def run():
    names = sorted(x.name for x in (T / "models").iterdir() if x.is_dir())
    assert len(names) == 42
    order = {}
    initial = {}
    rows = []
    roots = {}
    for name in names:
        seed, arm, path = name.split("_")
        m = T / "models" / name
        lines = (T / "logs" / name).read_text().splitlines()
        assert not any("Traceback" in l for l in lines)
        stamp = [l for l in lines if l.startswith(name + " ")][-1].split()[-1]
        assert order.setdefault((seed, path), stamp) == stamp
        if (m / "m0.pt").exists():
            assert initial.setdefault(seed, sha(m / "m0.pt")) == sha(m / "m0.pt")
        k = 1130 if arm == "prefix" else 5652
        assert (m / "done").read_text() == str(k)
        last = next(l for l in reversed(lines) if l.startswith(str(k) + " ["))
        _, elapsed, peak = last.rsplit(" ", 3)[1:]
        g, uid, ver, pid = json.loads((T / (name + ".json")).read_text())
        for p in m.glob("m*.pt"):
            assert (T / "probes" / f"{name}_{p.stem[1:]}.json").is_file()
        if arm == "prefix":
            h = sha(m / "m20.pt")
        else:
            h = sha(m / "weights_epoch_1.pt")
            assert (T / f"cross_{name}.npz").exists()
            for pref in (["", "secondary_"] if path == "normal" else [""]):
                for mode in ["direct", "cem"]:
                    tag = pref + name + "_" + mode
                    side = json.loads(
                        (T / f"out/{tag}_seed0/evaluation.txt.json").read_text()
                    )
                    data = json.loads((T / f"out/{tag}.json").read_text())
                    pairs = list(zip(side["eval_episodes"], side["eval_start_steps"]))
                    assert (
                        len(pairs) == len(set(pairs)) == 100
                        and roots.setdefault(pref, pairs) == pairs
                    )
                    assert (
                        sum(d["success"] for d in side["episodes"])
                        == data["success_rate"]
                    )
                    assert side["actor_warmstart_effective"] == (mode == "direct")
                    assert not side["action_history_protocol"][
                        "current_dataset_row_action_used"
                    ]
                    if mode == "cem":
                        assert side["num_samples"] == 300 and side["n_steps"] == 30
        rows.append(
            [
                name,
                g,
                uid,
                ver,
                pid,
                k - (1130 if path != "normal" and arm != "prefix" else 0),
                elapsed,
                peak,
                stamp,
                h,
            ]
        )
    assert len(order) == 9 and len(initial) == 3
    assert len(list((T / "probes").glob("*.json"))) == 234
    assert len(list(T.glob("pressure_*.json"))) == 12
    assert not set(e for e, t in roots[""]) & set(e for e, t in roots["secondary_"])
    with open(T / "receipts.csv", "w") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            "fit gpu uuid torch pid updates seconds peak_GB index_sha256 checkpoint_sha256".split()
        )
        writer.writerows(rows)
    print(
        "validated",
        len(rows),
        "jobs",
        sum(r[5] for r in rows),
        "updates",
        sum(float(r[6]) for r in rows) / 3600,
        "device hours",
    )


if __name__ == "__main__":
    run()
