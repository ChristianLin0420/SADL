"""Complete step-by-step audit including aggregate cost and witness checks."""

import gzip, json, shutil
from itertools import product
import numpy as np
import h5py, hdf5plugin
from experiments.cube.planning import PARAM, PLAN, DEST
from experiments.cube_review.verify import intervals
from .analysis import ROOT, OLD, OUT, SEEDS, save, dump, digest, read


def audit():
    old = read(OLD / "plans.json")
    plans = read(ROOT / "plans.json")
    switch = read(ROOT / "switch.json")
    assert switch["code"] == digest("experiments/correspondence/single.py")
    assert all(plans[k] == h for k, h in switch["completed"].items())
    shutil.copyfile(ROOT / "switch.json", OUT / "switch.json")
    uuids = {
        entry["receipt"]["physical_gpu"]: entry["receipt"]["cuda_uuid"]
        for entry in read(ROOT / "finals.json").values()
    }
    for n in ["plans", "planner_design"]:
        shutil.copyfile(ROOT / (n + ".json"), OUT / (n + ".json"))
    assert len(plans) == 144
    for p, h in read(ROOT / "planner_design.json").items():
        assert digest(p) == h
    tasks = read(OLD / "data.json")["planning"]
    ep = np.array(read(OLD / "split.json")["train"][:1024])
    assert not set(ep).intersection(t[0] for t in tasks)
    assert len(tasks) == len(set(x[0] for x in tasks)) == 50
    rows = []
    solves = []
    times = []
    with h5py.File(DEST, "r") as f, open(
        OUT / "traces.jsonl.gz", "wb"
    ) as buf, gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as dst:
        xyz = f["privileged_block_0_pos"]
        for s, a, kind in product(SEEDS, "ALCES", ["pure", "guide", "retrieve"]):
            k = f"{s}_{a}"
            new = a in "LC"
            orig = not new and kind == "pure"
            file = (
                OLD / k / "cem.json" if orig else ROOT / "plans" / k / (kind + ".json")
            )
            assert digest(file) == (old[k] if orig else plans[k + "_" + kind])
            d = read(file)
            if not orig:
                assert (
                    d["design"] == digest(ROOT / "planner_design.json")
                    and d["kind"] == kind
                )
                dst.write(
                    (
                        json.dumps({k + "_" + kind: d}, separators=(",", ":")) + "\n"
                    ).encode()
                )
            ref = read((ROOT if new else OLD) / "finals.json")[k]
            assert d["weights"] == (
                ref["weights"] if new else ref["snap"]["100"]["sha"]
            )
            device = s % 2 if orig or k + "_" + kind in switch["completed"] else 0
            assert (
                d["gpu"]["physical_gpu"] == device
                and d["gpu"]["cuda_uuid"] == uuids[device]
            )
            assert (
                d["solver"] == dict(PARAM, var_scale=0.35 if kind == "guide" else 1.0)
                and d["plan"] == PLAN
            )
            h = d["history"]
            assert (
                not h["target_action_visible"]
                and not h["current_dataset_row_action_used"]
            )
            assert len(d["solves"]) == 10
            if kind != "pure":
                assert (
                    d["bank"]["entries"] == 36864
                    and d["bank"]["k"] == 8
                    and d["bank"]["split"] == digest(OLD / "split.json")
                )
                assert len(d["witness"]) == 10
            key = kind[0].upper() + a
            label = dict(seed=s, arm=a, policy=kind, key=key, gpu=device)
            times.append(
                dict(
                    **label,
                    seconds=d["seconds"],
                    build=(d.get("bank") or {}).get("seconds", 0),
                    lookup=sum(q.get("lookup_seconds", 0) for q in d["solves"]),
                )
            )
            for i, r in enumerate(d["solves"]):
                live = sum(len(t["trace"]) > 5 * i for t in d["rows"])
                if kind != "pure":
                    ix = np.array(d["witness"][i])
                    assert (
                        ix.shape == (live, 8)
                        and r["queries"] == live
                        and 0 <= ix.min()
                        and ix.max() < 36864
                        and (np.diff(np.sort(ix, axis=1)) > 0).all()
                    )
                calls = 0 if kind == "retrieve" else live
                assert (
                    r["get_cost_calls"] == 30 * calls
                    and r["candidate_action_sequences"] == 9000 * calls
                    and r["candidate_action_steps"] == 45000 * calls
                    and r["actor_warmstart_enabled"] == 0
                )
                solves.append(dict(**label, iteration=i, live=live, **r))
            for i, ((e, st), r, flag) in enumerate(
                zip(tasks, d["rows"], d["success"], strict=True)
            ):
                assert (e, st) == (r["episode"], r["start"])
                x, g = xyz[201 * e + st], xyz[201 * e + st + 25]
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
                        **label,
                        task=i,
                        episode=e,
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
        len(t) == 9000
        and len(u) == 1800
        and t.groupby("task").initial_cm.nunique().max() == 1
    )
    dump(
        "audit",
        dict(
            trials=len(t),
            new_trials=7200,
            actions=t.steps.sum(),
            calls=u.get_cost_calls.sum(),
            sequences=u.candidate_action_sequences.sum(),
            blocks=u.candidate_action_steps.sum(),
            solves=len(u),
            successes=t.success.sum(),
            queries=u.queries.sum(),
        ),
    )
    return t


def analyze(t):
    stats = []
    for group, z in [
        ("all", t),
        ("moved", t[t.moved]),
        ("lift", t[t.lift]),
        ("near", t[~t.moved]),
        ("other", t[t.moved & ~t.lift]),
    ]:
        for m in ["success", "error_cm", "vertical_cm", "steps"]:
            values = {
                k: w.pivot(index="seed", columns="task", values=m).to_numpy()
                for k, w in z.groupby("key")
            }
            pairs = [
                "GL-PL",
                "GL-GA",
                "GL-RL",
                "RL-PL",
                "PL-PA",
                "PL-PC",
                "GL-GC",
                "GL-GE",
                "GL-GS",
                "RL-RA",
                "GA-PA",
                "GC-PC",
                "GE-PE",
                "GS-PS",
                "GA-RA",
                "GC-RC",
                "GE-RE",
                "GS-RS",
            ]
            for k in [*values, *pairs]:
                v = values[k] if "-" not in k else values[k[:2]] - values[k[3:]]
                assert np.isfinite(v).all()
                stats.append(
                    dict(
                        group=group,
                        metric=m,
                        key=k,
                        wins=(v > 0).sum(),
                        losses=(v < 0).sum(),
                        **intervals(v),
                    )
                )
    q = save("planner_stats", stats)
    r = q[(q.group == "moved") & (q.metric == "success")].set_index("key")
    assert r.n.min() == r.n.max() == 35
    a = r.loc["GL-PL"]
    dump(
        "utility",
        dict(
            primary=a.to_dict(),
            passed=a["mean"] >= 0.05 and a.cross_lo > 0,
            matched=r.loc["GL-GA"].to_dict(),
            retrieval=r.loc["GL-RL"].to_dict(),
        ),
    )
    print(r[["wins", "losses", "mean", "cross_lo", "cross_hi"]].round(4))


if __name__ == "__main__":
    analyze(audit())
