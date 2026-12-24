"""Audit original model hashes and raw CEM results against archived summaries."""

from pathlib import Path
import numpy as np
from .device import owner
import pandas as pd
from experiments.pusht.design import digest, read

ROOT = Path("runs/gate2af").resolve()
OUT = Path("docs/mh_peira/gate2a4")


def audit():
    expected = dict(
        horizon=5,
        action_block=5,
        receding_horizon=1,
        eval_budget=50,
        goal_offset_steps=25,
        num_samples=300,
        n_steps=30,
        topk=30,
        solver_batch_size=1,
        actor_warmstart=False,
        seed=42,
        episode_split="test",
    )
    table = pd.read_csv(OUT / "planner.csv", float_precision="round_trip")
    part = read(OUT / "partition.json")
    assert digest(ROOT / "planner_split.json") == part["planner"]
    assert read(ROOT / "planner_split.json")["splits"]["test"] == [
        v[0] for v in part["planning"]
    ]
    records = []
    for key, r in read(OUT / "finals.json").items():
        d = ROOT / key
        for k, n in [
            ("sha", "last.pt"),
            ("curve", "curve.json"),
            ("weights", "exports/pusht/weights_epoch_1.pt"),
        ]:
            assert digest(d / n) == r[k], key
        assert digest(d / "metrics.json") == read(OUT / "measurements.json")[key]
        assert digest(d / "planning.json") == read(OUT / "plans.json")[key]
        side = d / "primitive5/evaluation.txt.json"
        raw = read(side)
        p = read(d / "planning.json")
        assert p["config"] == expected and all(raw[k] == v for k, v in expected.items())
        assert p["gpu"] == raw["gpu_receipt"] and p["gpu"]["physical_gpu"] == owner(
            int(key[:4])
        )
        assert (
            digest(d / "cem_seed42/cache/checkpoints" / raw["policy"]) == r["weights"]
        )
        assert Path(raw["episode_split_manifest"]) == ROOT / "planner_split.json"
        assert [
            list(v) for v in zip(raw["eval_episodes"], raw["eval_start_steps"])
        ] == part["planning"]
        assert not raw["action_history_protocol"]["target_action_visible"]
        assert not raw["action_history_protocol"]["current_dataset_row_action_used"]
        assert not raw["actor_warmstart_effective"]
        tr = raw["solver_trace"]
        assert tr == p["trace"] and tr["installed"] and tr["get_cost_calls"] > 0
        assert tr["candidate_sequences"] == 300 * tr["get_cost_calls"]
        assert tr["candidate_action_steps"] == 5 * tr["candidate_sequences"]
        assert p["solves"] == raw["metrics"]["solver_timing"]["num_solves"] == 10
        seed, arm = int(key[:4]), key[-1]
        saved = table.loc[(table.seed == seed) & (table.arm == arm)]
        assert (
            len(raw["episodes"])
            == raw["num_eval"]
            == len(saved)
            == len(p["rows"])
            == len(raw["metrics"]["episode_successes"])
            == 50
        )
        assert sorted(v["env"] for v in raw["episodes"]) == list(range(50))
        for a, b, c in zip(raw["episodes"], p["rows"], saved.to_dict("records")):
            assert a["success"] == raw["metrics"]["episode_successes"][a["env"]]
            assert all(
                a["start_step" if k == "start" else k] == v == c[k]
                for k, v in b.items()
            )
            assert 0 <= a["angle_error"] <= np.pi and 0 <= a["xy_error"] < np.inf
        n = int(saved.success.sum())
        np.testing.assert_allclose(raw["metrics"]["success_rate"], 2 * n)
        records.append(
            dict(
                seed=seed,
                arm=arm,
                sha256=digest(side),
                success=n,
                episodes=len(saved),
                solves=p["solves"],
                calls=tr["get_cost_calls"],
                candidates=tr["candidate_sequences"],
                seconds=p["seconds"],
                gpu=p["gpu"]["physical_gpu"],
                deterministic=raw["numerics_end"]["deterministic_algorithms"],
            )
        )
    df = pd.DataFrame(records)
    assert len(df) == 40 and len(df.drop_duplicates(["seed", "arm"])) == 40
    df.to_csv(OUT / "cem_audit.csv", index=False)
    print(
        df.groupby("arm")[["episodes", "success", "calls", "seconds"]].sum().to_string()
    )
    print(
        "Matched every checkpoint, export, probe and planning hash. All 2000 CEM records match raw episode, start, success and both pose errors."
    )


if __name__ == "__main__":
    audit()
