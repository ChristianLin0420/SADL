"""Recheck every simulator step, endpoint identity, planner budget and paired comparison."""

import gzip, json
from itertools import product
import numpy as np
import pandas as pd
import hdf5plugin, h5py
from experiments.cube.planning import PARAM, PLAN, DEST
from .analysis import save, archive, OUT, ROOT, SEEDS, ARMS, digest, read, dump


def intervals(v):
    n, t = v.shape
    rng = np.random.default_rng(24681)
    i = rng.integers(n, size=(10000, n))
    j = rng.integers(t, size=(10000, t))
    out = dict(mean=v.mean(), n=t)
    for k, b in [
        ("seed", v.mean(1)[i].mean(1)),
        ("task", v.mean(0)[j].mean(1)),
        ("cross", v[i[:, :, None], j[:, None, :]].mean((1, 2))),
    ]:
        out[k + "_lo"], out[k + "_hi"] = np.percentile(b, [2.5, 97.5])
    return out


def main():
    archive("plans")
    plans = read(ROOT / "plans.json")
    tasks = read(ROOT / "data.json")["planning"]
    finals = read(ROOT / "finals.json")
    assert len(tasks) == len(set(p[0] for p in tasks)) == 50
    rows = []
    solves = []
    times = []
    with h5py.File(DEST, "r") as f, open(
        OUT / "traces.jsonl.gz", "wb"
    ) as disk, gzip.GzipFile(fileobj=disk, mode="wb", mtime=0) as dst:
        xyz = f["privileged_block_0_pos"]
        for s, a in product(SEEDS, ARMS):
            k = f"{s}_{a}"
            file = ROOT / k / "cem.json"
            assert digest(file) == plans[k]
            d = read(file)
            dst.write((json.dumps({k: d}, separators=(",", ":")) + "\n").encode())
            assert d["weights"] == finals[k]["snap"]["100"]["sha"]
            assert (
                d["gpu"]["physical_gpu"] == s % 2
                and d["gpu"]["cuda_uuid"] == finals[k]["receipt"]["cuda_uuid"]
            )
            assert d["solver"] == PARAM and d["plan"] == PLAN
            h = d["history"]
            assert (
                not h["target_action_visible"]
                and not h["current_dataset_row_action_used"]
            )
            assert len(d["solves"]) == 10
            times.append(dict(seed=s, arm=a, seconds=d["seconds"]))
            for i, r in enumerate(d["solves"]):
                live = sum(len(row["trace"]) > 5 * i for row in d["rows"])
                assert (
                    r["get_cost_calls"] == 30 * live
                    and r["candidate_action_sequences"] == 9000 * live
                )
                assert (
                    r["candidate_action_steps"] == 45000 * live
                    and r["actor_warmstart_enabled"] == 0
                )
                solves.append(dict(seed=s, arm=a, iteration=i, **r))
            for i, ((ep, st), r, flag) in enumerate(
                zip(tasks, d["rows"], d["success"], strict=True)
            ):
                assert (r["episode"], r["start"]) == (ep, st)
                x, g = xyz[201 * ep + st], xyz[201 * ep + st + 25]
                np.testing.assert_allclose([r["initial"], r["goal"]], [x, g], atol=1e-7)
                seq = r["trace"]
                assert 0 < len(seq) <= 50
                hit = []
                for v in seq:
                    assert np.max(np.abs(np.subtract(v["goal"], g))) < 1e-6
                    err = np.subtract(v["pos"], g)
                    hit.append(np.linalg.norm(err) <= 0.04)
                    assert v["hit"] == hit[-1]
                assert flag == r["success"] == any(hit)
                first = hit.index(True) + 1 if flag else None
                assert len(seq) == (first or 50)
                start = np.linalg.norm(g - x)
                rows.append(
                    dict(
                        seed=s,
                        arm=a,
                        task=i,
                        episode=ep,
                        start=st,
                        initial_cm=100 * start,
                        dz_cm=100 * (g[2] - x[2]),
                        moved=start > 0.04,
                        lift=g[2] - x[2] > 0.04,
                        success=int(flag),
                        first=first,
                        steps=len(seq),
                        error_cm=100 * np.linalg.norm(err),
                        vertical_cm=100 * abs(err[2]),
                    )
                )
    t = save("planner", rows)
    u = save("solves", solves)
    save("planning_times", times)
    assert (
        len(t) == 2400
        and len(u) == 480
        and t.groupby("task").initial_cm.nunique().max() == 1
    )
    stats = []
    for name, z in [
        ("all", t),
        ("moved", t[t.moved]),
        ("lift", t[t.lift]),
        ("near", t[~t.moved]),
        ("moved_other", t[t.moved & ~t.lift]),
    ]:
        if z.empty:
            continue
        for m in ["success", "error_cm", "vertical_cm", "steps"]:
            values = {
                a: z[z.arm == a]
                .pivot(index="seed", columns="task", values=m)
                .to_numpy()
                for a in ARMS
            }
            for k in [*ARMS, "EA", "LA", "SA", "ES", "EL"]:
                v = values[k] if len(k) == 1 else values[k[0]] - values[k[1]]
                assert np.isfinite(v).all()
                stats.append(dict(group=name, metric=m, key=k, **intervals(v)))
    q = save("planner_stats", stats)
    print(
        q[
            (q.metric == "success")
            & (q.key.isin(["A", "E", "L", "S", "EA", "LA", "SA"]))
        ][["group", "key", "n", "mean", "cross_lo", "cross_hi"]]
        .round(4)
        .to_string(index=False)
    )
    dump(
        "audit",
        dict(
            endpoints=len(plans),
            tasks=len(tasks),
            trials=len(rows),
            actions=int(t.steps.sum()),
            calls=int(u.get_cost_calls.sum()),
            sequences=int(u.candidate_action_sequences.sum()),
            blocks=int(u.candidate_action_steps.sum()),
            solves=len(u),
            successes=int(t.success.sum()),
        ),
    )


if __name__ == "__main__":
    main()
