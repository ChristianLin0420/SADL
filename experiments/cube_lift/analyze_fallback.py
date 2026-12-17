"""Verify independent lower rollouts and summarize paired reproducibility."""

import argparse

import numpy as np
from scipy.stats import beta

from experiments.pusht.design import digest, freeze, read
from .analyze import crossed, table
from .design import ARMS, ROOT, SEEDS, TOL

OUTPUT = ROOT / "paper_fallback"
FIELDS = ("tasks", "tr", "command", "contact", "start", "goal", "hit_time")


def validate(path, ids, uuid):
    with np.load(path) as obj:
        assert np.array_equal(obj["tasks"], ids)
        assert not obj["reused"].any() and not obj["route"].any()
        assert str(obj["uuid"]) == uuid and int(obj["egl"]) == 0
        xyz = obj["tr"]
        mask = np.isfinite(xyz).all(axis=-1)
        length = mask.sum(1)
        assert length.min() > 0 and np.array_equal(mask, np.arange(50) < length[:, None])
        hit = np.linalg.norm(xyz - obj["goal"][:, None], axis=2) <= TOL
        first = np.where(hit.any(1), hit.argmax(1) + 1, 0)
        assert np.array_equal(obj["hit_time"], first)
        assert np.array_equal(obj["work"], 1280 * ((length + 4) // 5))
        assert np.isfinite(obj["command"][mask]).all()
        assert (np.abs(obj["command"][mask]) <= 1.).all()
        return {field: obj[field] for field in FIELDS} | {
            "wall_s": float(obj["seconds"]), "scores": int(obj["work"].sum()),
        }


def command_delta(a, b):
    # Compare the raw bytes of commands actually executed, ignoring padding.
    exact = a[np.isfinite(a)].tobytes() == b[np.isfinite(b)].tobytes()
    common = np.isfinite(a) & np.isfinite(b)
    return exact, float(np.abs(a[common] - b[common]).max(initial=0.))


def upper_probability(count, n):
    return float(beta.ppf(.95, count + 1, n - count)) if count < n else 1.


def analyze(allow_partial):
    uuid = read(ROOT / "environment.json")["gpu0"].split(", ")[1]
    cases = read(ROOT / "design.json")["cases"]
    ids = [row["id"] for row in cases if row["split"] == "test" and row["direction"] == "lower"]
    assert len(ids) == 160
    rows, files = [], []
    routing = sorted(OUTPUT.glob("routing_independent_*.npz"))
    for path in routing:
        with np.load(path) as data:
            assert ids == data["tasks"].tolist() and not data["route"].any()
    for arm in ARMS:
        for seed in SEEDS:
            prefix = f"independent_{seed}_{arm}_"
            paths = [OUTPUT / f"{prefix}{mode}/trial.npz" for mode in ("base", "matched")]
            if allow_partial and not all(path.is_file() for path in paths):
                continue
            a, b = [validate(path, ids, uuid) for path in paths]
            assert np.array_equal(a["start"], b["start"])
            assert np.array_equal(a["goal"], b["goal"])
            for mode, path, trial in zip(("base", "matched"), paths, (a, b)):
                files.append(dict(arm=arm, seed=seed, policy=mode, path=str(path),
                                  sha256=digest(path), seconds=trial["wall_s"], scores=trial["scores"]))
            with np.load(ROOT / f"test_{seed}_{arm}_base/trial.npz") as original:
                old_pos = {task: index for index, task in enumerate(original["tasks"])}
                ix = [old_pos[task] for task in ids]
                old_hit, old_cmd, old_tr = (original[name][ix] for name in ("hit_time", "command", "tr"))
            for j, identifier in enumerate(ids):
                x, y = int(a["hit_time"][j]), int(b["hit_time"][j])
                exact, command = command_delta(a["command"][j], b["command"][j])
                match_original, historical_command = command_delta(a["command"][j], old_cmd[j])
                release = np.abs(a["tr"][j] - b["tr"][j])
                historical_position = np.abs(a["tr"][j] - old_tr[j])
                old_best = np.nanmin(np.linalg.norm(old_tr[j] - a["goal"][j], axis=-1))
                new_best = np.nanmin(np.linalg.norm(a["tr"][j] - a["goal"][j], axis=-1))
                rows.append(dict(
                    arm=arm, seed=seed, task=identifier, hit_base=x, hit_matched=y,
                    hit_original=int(old_hit[j]), exact_command=int(exact),
                    exact_original_command=int(match_original),
                    exact_contact_count=int(np.array_equal(a["contact"][j], b["contact"][j])),
                    max_command_delta=command, max_coordinate_delta_m=float(np.nanmax(release)),
                    original_max_command_delta=historical_command,
                    original_max_coordinate_delta_m=float(np.nanmax(historical_position)),
                    original_best_cm=float(old_best * 100), replay_base_best_cm=float(new_best * 100),
                ))
    if not rows:
        print("No complete pairs yet.")
        return
    summary = dict(complete=len(rows) == 5760, comparisons=len(rows),
                   individual_executions=2 * len(rows), reused=0, cuda_uuid=uuid, egl=0,
                   design_sha256=digest(ROOT / "design.json"),
                   sum_worker_s=sum(f["seconds"] for f in files), scores=sum(f["scores"] for f in files))
    estimates = {}
    harmful_goals = set()
    for arm in ARMS:
        cohort = [row for row in rows if row["arm"] == arm]
        if not cohort:
            continue
        x, y, old = (np.array([r[field] for r in cohort]) for field in ("hit_base", "hit_matched", "hit_original"))
        diff = (y > 0).astype(int) - (x > 0)
        changes = (x > 0).astype(int) - (old > 0)
        harmful_goals.update(r["task"] for r, change in zip(cohort, diff) if change < 0)
        estimate = dict(
            pairs=len(x), base=int(np.count_nonzero(x)), matched=int(np.count_nonzero(y)),
            wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
            timing_diff=int(np.count_nonzero(x != y)),
            command_diff=sum(not r["exact_command"] for r in cohort),
            contact_diff=sum(not r["exact_contact_count"] for r in cohort),
            max_coordinate_delta_m=max(r["max_coordinate_delta_m"] for r in cohort),
            max_command_delta=max(r["max_command_delta"] for r in cohort),
            original_wins=int((changes > 0).sum()), original_losses=int((changes < 0).sum()),
            original_timing_diff=int(np.count_nonzero(x != old)),
            original_command_diff=sum(not r["exact_original_command"] for r in cohort),
        )
        estimate["success_effect"] = crossed(diff.reshape(-1, len(ids)))
        estimates[arm] = estimate
    summary["arms"] = estimates
    if summary["complete"]:
        assert len(routing) == 4
        summary["harmful_goals"] = len(harmful_goals)
        summary["harmful_goal_upper_95"] = upper_probability(len(harmful_goals), len(ids))
        summary["above_margin"] = all(x["success_effect"]["lo_one_sided"] > -.03
                                      for x in estimates.values())
        summary["original_confirmation_decision"] = read(ROOT / "confirmation_decision.json")
        summary["original_confirmation_decision_sha256"] = digest(ROOT / "confirmation_decision.json")
    name = "independent" if summary["complete"] else f"partial_v2_{len(rows)}"
    table(OUTPUT / f"{name}_pairs.csv", rows)
    table(OUTPUT / f"{name}_files.csv", files)
    freeze(OUTPUT / f"{name}_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    analyze(parser.parse_args().allow_partial)
