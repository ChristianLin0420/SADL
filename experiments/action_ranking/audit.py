"""Export finite archived evidence and reconstruct success and ranking summaries."""

import json
import shutil

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd
from experiments.cube.frames import DEST
from experiments.pusht.design import digest, read
from .analyze import OUT, summarize
from .bank import ARMS, POOL, ROOT, SEEDS, proposals, case_index, save_npz
from .control import CANDIDATES, ITERATIONS

CONTRASTS = {
    "L modified - L ordinary": [("L_modified", 1), ("L_ordinary", -1)],
    "A modified - A ordinary": [("A_modified", 1), ("A_ordinary", -1)],
    "L - A ordinary": [("L_ordinary", 1), ("A_ordinary", -1)],
    "L - A modified": [("L_modified", 1), ("A_modified", -1)],
    "Difference of score effects": [
        ("L_modified", 1),
        ("L_ordinary", -1),
        ("A_modified", -1),
        ("A_ordinary", 1),
    ],
}


def archive():
    design = read(ROOT / "design.json")
    tasks = design["tasks"]
    selection = read(ROOT / "selection.json")
    for name in ("design.json", "selection.json", "score-freeze.sha256"):
        shutil.copyfile(ROOT / name, OUT / name)
    for line in (ROOT / "score-freeze.sha256").read_text().splitlines():
        sha, path = line.split()
        assert digest(path) == sha
    for path, sha in design["files"].items():
        assert digest(path) == sha
    physical = []
    bank = []
    with h5py.File(DEST, "r") as dataset:
        for row in tasks:
            with np.load(ROOT / f"bank_{row['id']:02d}.npz") as d:
                raw, donors = proposals(dataset, row)
                np.testing.assert_array_equal(raw, d["raw"])
                np.testing.assert_array_equal(donors, d["donated"])
                idx = case_index(row)
                np.testing.assert_array_equal(
                    d["target"], dataset["privileged_block_0_pos"][idx + 25]
                )
                np.testing.assert_array_equal(d["start"], dataset["pixels"][idx])
                np.testing.assert_array_equal(d["goal"], dataset["pixels"][idx + 25])
                distance = np.linalg.norm(d["pos"] - d["target"], axis=-1)
                assert distance[POOL, -1] < 0.04
                assert np.isfinite(distance).all()
                for k, label in enumerate(
                    ["gaussian"] * 64
                    + ["coherent"] * 32
                    + ["train"] * 32
                    + ["expert"]
                    + ["expert_perturbed"] * 7
                ):
                    physical.append(
                        dict(
                            **row,
                            candidate=k,
                            family=label,
                            terminal_cm=100 * distance[k, -1],
                            best_cm=100 * distance[k].min(),
                            contact=d["touch"][k].mean(),
                            terminal_hit=distance[k, -1] <= 0.04,
                            hit=distance[k].min() <= 0.04,
                        )
                    )
                bank.append(
                    {
                        k: d[k]
                        for k in ["raw", "pos", "touch", "target", "xyz0", "donated"]
                    }
                )
    pd.DataFrame(physical).rename(columns={"id": "task"}).to_csv(
        OUT / "candidate_physics.csv", index=False, float_format="%.10g"
    )
    save_npz(
        OUT / "candidate_bank.npz",
        **{k: np.stack([r[k] for r in bank]) for k in bank[0]},
    )
    scores = {}
    for name in ["val", "test"]:
        for key, ref in design["checkpoints"].items():
            with np.load(ROOT / f"{key}_{name}.npz") as p:
                assert str(p["sha"]) == ref["weight"]
                scores[name + "_" + key] = p["scores"]
    save_npz(OUT / "scores.npz", **scores)
    a = pd.read_csv(OUT / "ranking_test.csv")
    np.testing.assert_allclose(
        a.regret_cm, a.encoding_cm + a.dynamics_cm, rtol=1e-7, atol=1e-8
    )
    assert len(a) == 12 * 5 * 32 * 5 * 2
    stats = []
    common = a.query("subset=='common' and arm=='L' and score=='latent'")
    per_case = common.groupby("task").first()
    print(
        "Candidate oracle per task",
        per_case.groupby("direction")[
            [
                "oracle_hit",
                "terminal_oracle_hit",
                "best_cm",
                "initial_cm",
                "uniform_hit",
            ]
        ]
        .mean()
        .to_dict(),
        flush=True,
    )
    test = [r for r in tasks if r["split"] == "test"]
    controls = {}
    for s in SEEDS:
        for arm in "AL":
            key = f"{s}_{arm}"
            for use, method in [(0, "ordinary"), (1, "modified")]:
                with np.load(ROOT / f"control_{key}_{use}.npz") as p:
                    x = dict(p)
                label = arm + "_" + method
                assert int(x["gpu"]) == 0 and str(x["uuid"]).startswith("GPU-")
                assert str(x["selection_sha"]) == digest(ROOT / "selection.json")
                assert str(x["choice"]) == (selection["choice"] if use else "latent")
                assert x["tasks"].tolist() == [r["id"] for r in test]
                dist = np.linalg.norm(x["tr"] - x["goal"][:, None], axis=-1)
                lens = np.isfinite(dist).sum(1)
                assert all(
                    np.sum(lens > 5 * i) == work for i, work in enumerate(x["work"])
                )
                total_work = int(x["work"].sum() * CANDIDATES * ITERATIONS)
                for i, r in enumerate(test):
                    rpos = x["tr"][i, : lens[i]]
                    commands = x["command"][i, : lens[i]]
                    np.testing.assert_array_equal(x["goal"][i], bank[r["id"]]["target"])
                    assert np.isfinite(commands).all() and np.max(np.abs(commands)) <= 1
                    assert np.isfinite(rpos).all()
                    err = dist[i, : lens[i]]
                    ok = err[-1] <= 0.04
                    assert (err[:-1] > 0.04).all() and (ok or len(err) == 50)
                    stats.append(
                        dict(
                            seed=s,
                            arm=arm,
                            method=method,
                            key=label,
                            task=r["id"],
                            direction=r["direction"],
                            success=int(ok),
                            terminal_cm=100 * err[-1],
                            vertical_cm=100 * abs(rpos[-1, 2] - x["goal"][i, 2]),
                            steps=len(err),
                            first_hit=len(err) if ok else np.nan,
                            initial_cm=100
                            * np.linalg.norm(x["start"][i] - x["goal"][i]),
                            candidates=CANDIDATES * ITERATIONS * ((len(err) + 4) // 5),
                            receipt=str(x["uuid"]),
                        )
                    )
                assert sum(r["candidates"] for r in stats[-len(test) :]) == total_work
                controls[key + "_" + str(use)] = x
    payload = {f"{key}_{n}": p[n] for key, p in controls.items() for n in p}
    save_npz(OUT / "control_traces.npz", **payload)
    t = pd.DataFrame(stats)
    assert len(t) == 1536
    t.to_csv(OUT / "control.csv", index=False, float_format="%.10g")
    results = []
    summarize(
        t, results, ["success", "terminal_cm", "vertical_cm", "steps"], CONTRASTS, "CEM"
    )
    d = pd.DataFrame(results)
    d.to_csv(OUT / "control_stats.csv", index=False, float_format="%.10g")
    main = (
        d.query(
            "direction=='all' and metric=='success' and contrast=='L modified - L ordinary'"
        )
        .iloc[0]
        .to_dict()
    )
    (OUT / "decision.json").write_text(
        json.dumps(
            dict(
                primary=main,
                passed=main["mean"] >= 0.05 and main["lo"] > 0,
                choice=selection["choice"],
                n_trials=len(t),
                candidates=int(t.candidates.sum()),
                gpu=0,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        t.groupby(["key", "direction"])[
            ["success", "terminal_cm", "vertical_cm", "steps"]
        ]
        .agg(["sum", "mean"])
        .round(3)
        .to_string()
    )
    print(
        d.query("direction=='all' and metric in ['success','terminal_cm']").to_string(
            index=False
        )
    )
    print(main, flush=True)


if __name__ == "__main__":
    archive()
