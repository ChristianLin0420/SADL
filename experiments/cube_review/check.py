"""Offline integrity and paired-estimate checks for the published Cube tables."""

import gzip, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("docs/mh_peira/cube")


def main():
    def table(name):
        return pd.read_csv(ROOT / (name + ".csv"))

    def record(name):
        return json.loads((ROOT / (name + ".json")).read_text())

    f = record("freeze")
    t = table("training")
    e = table("endpoints")
    p = table("planner")
    c = table("curves")
    assert len(e) == 48 and t.steps.sum() == 212604 and p.shape[0] == 2400
    assert t.groupby("gpu").size().to_dict() == {0: 24, 1: 24}
    assert len(set(sum(record("split").values(), []))) == 10000
    for k, sha in f["files"].items():
        path = Path(k)
        if k.startswith("runs/"):
            path = ROOT / path.name
            if not path.exists() or "4299_A" in k:
                continue
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, k
    for arm in "AELS":
        v = c[(c.split == "test") & (c.arm == arm)].pivot(
            index="seed", columns="pct", values="Z_height"
        )
        early = v.loc[:, :50]
        np.testing.assert_allclose(
            np.trapezoid(early, x=early.columns, axis=1) / 50,
            e[e.arm == arm].sort_values("seed").Z_early,
        )
    z = e.pivot(index="seed", columns="arm", values="Z_early")
    d = (z.E - z.A).to_numpy()
    i = np.random.default_rng(24681).integers(12, size=(10000, 12))
    ci = np.percentile(d[i].mean(1), [2.5, 97.5])
    q = table("comparisons").query("contrast=='EA' and metric=='Z_early'").iloc[0]
    np.testing.assert_allclose([d.mean(), *ci], [q["mean"], q.lower, q.upper])
    assert record("decision")["acquisition"] == bool(
        d.mean() >= 0.05 and (d > 0).sum() >= 8 and ci[0] > 0
    )
    plans = record("plans")
    seen = set()
    with gzip.open(ROOT / "traces.jsonl.gz", "rt") as lines:
        for line in lines:
            ((key, trace),) = json.loads(line).items()
            assert key not in seen
            seen.add(key)
            assert (
                hashlib.sha256(
                    (json.dumps(trace, indent=2) + "\n").encode()
                ).hexdigest()
                == plans[key]
            )
            v = p[(p.seed == int(key[:4])) & (p.arm == key[-1])].sort_values("task")
            for a, b in zip(v.itertuples(), trace["rows"], strict=True):
                assert a.episode == b["episode"] and a.start == b["start"]
                err = np.array([x["pos"] for x in b["trace"]]) - b["goal"]
                hits = np.linalg.norm(err, axis=1) <= 0.04
                assert a.success == any(hits) == b["success"]
                assert a.steps == len(err) == (np.argmax(hits) + 1 if any(hits) else 50)
                np.testing.assert_allclose(
                    [a.error_cm, a.vertical_cm],
                    100 * np.array([np.linalg.norm(err[-1]), abs(err[-1, 2])]),
                )
    assert len(seen) == 48
    print("Cube archive verified", d.mean(), ci, len(p))


if __name__ == "__main__":
    main()
