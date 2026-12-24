"""Paired outcomes, physical candidate audit and the development decision."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import beta

from experiments.pusht.design import freeze, read
from .design import ROOT, SEEDS, TOL


def table(path, records):
    if not records:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def crossed(delta, seed=24681, other_direction=None):
    """Cross checkpoint seeds with independent whole goals within each direction."""
    m, _ = delta.shape
    gen = np.random.default_rng(seed)
    rows = gen.multinomial(m, np.full(m, 1/m), 10000) / m

    def draw(values):
        assert values.shape[0] == m
        n = values.shape[1]
        cols = gen.multinomial(n, np.full(n, 1/n), 10000) / n
        return np.einsum("bi,ij,bj->b", rows, values, cols, optimize=True)

    draws = draw(delta)
    mean = delta.mean()
    if other_direction is not None:
        draws = (draws + draw(other_direction)) / 2.
        mean = (mean + other_direction.mean()) / 2.
    return dict(difference=float(mean), lo=float(np.quantile(draws, .025)),
                hi=float(np.quantile(draws, .975)), lo_one_sided=float(np.quantile(draws, .05)),
                lo_bonferroni=float(np.quantile(draws, .0125)))


def extract_trials(root, phase, cases):
    rows = []
    for source in sorted(root.glob(f"{phase}_*/trial.npz")):
        parts = source.parent.name.split("_")
        if len(parts) != 4:
            continue
        _, seed, arm, mode = parts
        with np.load(source) as obj:
            tr, goal, start = obj["tr"], obj["goal"], obj["start"]
            mask = np.isfinite(tr[..., 0])
            length = mask.sum(1)
            assert np.array_equal(mask, np.arange(50) < length[:, None]) and length.min() > 0
            d = np.linalg.norm(tr - goal[:, None], axis=-1)
            hit = (d <= TOL).any(1)
            times = np.where(hit, (d <= TOL).argmax(1) + 1, 0)
            assert np.array_equal(times, obj["hit_time"])
            assert np.array_equal(obj["work"], 1280 * ((length + 4) // 5))
            assert np.isfinite(obj["command"][mask]).all()
            assert (np.abs(obj["command"][mask]) <= 1.).all()
            assert obj["egl"] == 0
            terminal = tr[np.arange(len(tr)), length - 1]
            if mode != "base":
                with np.load(root / f"{phase}_{seed}_{arm}_base/trial.npz") as base:
                    fallback = ~obj["route"]
                    assert np.array_equal(obj["reused"], fallback)
                    for metric in ("command", "tr", "contact", "hit_time", "work"):
                        assert np.array_equal(obj[metric][fallback], base[metric][fallback], equal_nan=True)
            dz = tr[..., 2] - start[:, None, 2]
            for i, task in enumerate(obj["tasks"]):
                rows.append(dict(
                    seed=int(seed), arm=arm, mode=mode, task=int(task), direction=cases[task]["direction"],
                    routed=int(obj["route"][i]), reused=int(obj["reused"][i]), success=int(hit[i]),
                    first_hit=int(times[i]), steps=int(length[i]), stop_cm=float(d[i, length[i] - 1] * 100),
                    stop_z_cm=float((terminal[i, 2] - goal[i, 2]) * 100),
                    stop_xy_cm=float(np.linalg.norm((terminal[i] - goal[i])[:2]) * 100),
                    initial_dz_cm=float((goal[i, 2] - start[i, 2]) * 100),
                    peak_rise_cm=float(np.nanmax(dz[i]) * 100), bilateral_steps=int((obj["contact"][i] == 2).sum()),
                    scores=int(obj["work"][i]), gpu=str(obj["uuid"]),
                    file_seconds=float(obj["seconds"]), file_retrieval_seconds=float(obj["retrieval_seconds"]),
                ))
    return rows


def extract_audit(root, phase, cases):
    rows = []
    for source in sorted(root.glob(f"{phase}_*/physics_bank_*.npz")):
        parts = source.parent.name.split("_")
        if len(parts) != 4:
            continue
        _, seed, arm, mode = parts[:4]
        row = int(source.stem.rsplit("_", 1)[1])
        bank_file = source.with_name(source.stem.split("physics_", 1)[1].rsplit("_", 1)[0] + ".npz")
        with np.load(source) as obj, np.load(bank_file) as bank:
            task = int(obj["task"])
            j = obj["terminal"]
            elite = bank["elite"][row] + 160 * np.arange(8)[:, None]
            elite = elite.ravel()
            hit = obj["terminal_hit"]
            u = bank["score"][row].ravel().astype(float)
            best = int(np.argmin(j[:-1]))
            argmin = int(np.argmin(u))
            step = int(obj["step"])
            assert len(hit) == 1281 and np.array_equal(hit, j <= TOL**2)
            rows.append(dict(
                seed=int(seed), arm=arm, mode=mode, task=task, direction=cases[task]["direction"],
                step=step, terminal_coverage=int(hit[:-1].any()), transient_coverage=int((obj["first"][:-1] > 0).any()),
                elite_hit=int(hit[elite].any()), mean_hit=int(hit[-1]), argmin_hit=int(hit[argmin]),
                best_cm=float(np.sqrt(j[best]) * 100), best_any_cm=float(np.sqrt(obj["best"][:-1].min()) * 100),
                chosen_cm=float(np.sqrt(j[-1]) * 100), chosen_prefix_cm=float(np.sqrt(obj["progress5"][-1]) * 100),
                mean_contact=int(obj["contact"][-1]), mean_bilateral=int(obj["bilateral"][-1]),
                mean_peak_cm=float(obj["peak"][-1] * 100), mean_drop_cm=float(obj["drop"][-1] * 100),
                mean_horizontal_cm=float(obj["horizontal"][-1] * 100),
                mean_vertical_cm=float(obj["vertical"][-1] * 100), mean_in_radius=int(obj["in_radius"][-1]),
                terminal_hits=int(hit[:-1].sum()), elite_hits=int(hit[elite].sum()),
                scored_regret_m2=float(j[argmin] - j[best]), oracle_m2=float(j.min()),
                mean_regret_m2=float(j[-1] - j.min()), actual_m2=float(j[-1]),
                simulations=int(obj["unique"]), cpu_s=float(obj["seconds"]),
            ))
    return rows


def paired(rows, direction, arm, mode, value, index=None):
    a = {(r["seed"], r["task"]): r[value] for r in rows
         if r["direction"] == direction and r["arm"] == arm and r["mode"] == "base"}
    b = {(r["seed"], r["task"]): r[value] for r in rows
         if r["direction"] == direction and r["arm"] == arm and r["mode"] == mode}
    paired_keys = set(a) & set(b)
    if not paired_keys:
        return None
    seeds, goals = (sorted({k[i] for k in paired_keys}) for i in (0, 1))
    if len(paired_keys) != len(seeds) * len(goals):
        return None
    x = np.array([[a[s, t] for t in goals] for s in seeds])
    y = np.array([[b[s, t] for t in goals] for s in seeds])
    if index is None:
        return x, y
    return x, y, seeds, goals


def summary(rows, cov, route, phase):
    result = dict(phase=phase, route=route, control=[], coverage=[])
    for direction in ("lift", "lower"):
        for arm in "ALC":
            for mode in ("matched", "random"):
                for data, metric, field in (
                    (rows, "success", "control"),
                    (rows, "stop_cm", "control"),
                    (rows, "bilateral_steps", "control"),
                    (cov, "terminal_coverage", "coverage"),
                    (cov, "transient_coverage", "coverage"),
                    (cov, "elite_hit", "coverage"),
                    (cov, "mean_hit", "coverage"),
                    (cov, "oracle_m2", "coverage"),
                    (cov, "mean_regret_m2", "coverage"),
                    (cov, "actual_m2", "coverage"),
                ):
                    pairs = paired(data, direction, arm, mode, metric)
                    if pairs is None:
                        continue
                    a, b = pairs
                    result[field].append(dict(
                        direction=direction, arm=arm, mode=mode, metric=metric, seeds=a.shape[0], goals=a.shape[1],
                        base=float(a.mean()), alternative=float(b.mean()), **crossed(b - a),
                    ))
    result["matched_vs_random"] = []
    for direction in ("lift", "lower"):
        for metric in ("success", "stop_cm", "bilateral_steps"):
            m = paired(rows, direction, "L", "matched", metric, True)
            r = paired(rows, direction, "L", "random", metric, True)
            if m is not None and r is not None and m[2:] == r[2:]:
                result["matched_vs_random"].append(dict(
                    direction=direction, metric=metric, seeds=len(m[2]), goals=len(m[3]),
                    **crossed(m[1] - r[1]),
                ))
    result["balanced_success"] = []
    result["absolute_representation_contrasts"] = []
    for arm in "ALC":
        lift = paired(rows, "lift", arm, "matched", "success", True)
        lower = paired(rows, "lower", arm, "matched", "success", True)
        if lift is None or lower is None or lift[2] != lower[2]:
            continue
        a, b = lift[:2]
        c, d = lower[:2]
        result["balanced_success"].append(dict(
            arm=arm, seeds=len(lift[2]), goals=len(lift[3])+len(lower[3]),
            base=float((a.mean()+c.mean())/2), matched=float((b.mean()+d.mean())/2),
            **crossed(b-a, other_direction=d-c),
        ))
        late_lift = paired(rows, "lift", "L", "matched", "success", True)
        late_lower = paired(rows, "lower", "L", "matched", "success", True)
        if arm != "L" and late_lift is not None and late_lower is not None \
                and late_lift[2:] == lift[2:] and late_lower[2:] == lower[2:]:
            for i, mode in enumerate(("base", "matched")):
                for group, observed, late in (("lift", lift, late_lift), ("lower", lower, late_lower)):
                    result["absolute_representation_contrasts"].append(dict(
                        direction=group, mode=mode, control=arm, **crossed(late[i]-observed[i]),
                    ))
                result["absolute_representation_contrasts"].append(dict(
                    direction="balanced", mode=mode, control=arm,
                    **crossed(late_lift[i]-lift[i], other_direction=late_lower[i]-lower[i]),
                ))
    result["interactions"] = []
    for arm in "AC":
        late = paired(rows, "lift", "L", "matched", "success", True)
        comparison = paired(rows, "lift", arm, "matched", "success", True)
        if late is not None and comparison is not None and late[2:] == comparison[2:]:
            a, b = late[:2]
            c, d = comparison[:2]
            result["interactions"].append(dict(control=arm, **crossed((b - a) - (d - c))))
    return result


def read_routing(root, phase, cases):
    files = sorted(root.glob(f"routing_{phase}_*.npz"))
    assert files
    with np.load(files[0]) as obj:
        lower = np.array([cases[t]["direction"] == "lower" for t in obj["tasks"]])
        routed = obj["route"]
        rows = [dict(task=int(task), direction=cases[task]["direction"], route=int(flag), dz_est_cm=float(dz * 100),
                     dz_true_cm=float((g[2] - s[2]) * 100))
                for task, flag, dz, s, g in zip(obj["tasks"], routed, obj["estimate"], obj["start"], obj["goal"], strict=True)]
    for file in files[1:]:
        with np.load(file) as other:
            assert np.array_equal(routed, other["route"])
            assert np.array_equal([r["task"] for r in rows], other["tasks"])
    err = int(routed[lower].sum())
    n = lower.sum()
    bound = float(beta.ppf(.95, err + 1, n - err)) if err < n else 1.
    return rows, dict(lift_routed=int(routed[~lower].sum()), lifts=int((~lower).sum()),
                      lower_routed=err, lowers=int(n), lower_false_route_upper_95=bound)



def coverage_labels(root, phase, cases, route):
    lift = [r["task"] for r in route if r["direction"] == "lift" and
            (phase == "val" or cases[r["task"]]["audit"])]
    activated = {r["task"]: bool(r["route"]) for r in route}
    pair = np.full((2, len(SEEDS), len(lift)), np.nan)
    csv_rows = []
    for m, mode in enumerate(("base", "matched")):
        for i, seed in enumerate(SEEDS):
            for k, task in enumerate(lift):
                alias = mode == "matched" and not activated[task]
                file = root / f"{phase}_{seed}_L_{'base' if alias else mode}" / f"coverage_{task:03}.npz"
                witness = file.with_name(f"witness_{task:03}.npz")
                if witness.exists() and file.exists():
                    with np.load(file) as fact:
                        assert int(fact["hit"]) == 1
                if not file.exists() and witness.exists():
                    file = witness
                if file.exists():
                    with np.load(file) as row:
                        assert int(row["task"]) == task
                        pair[m, i, k] = int(row["hit"])
                        csv_rows.append(dict(seed=seed, mode=mode, task=task, hit=int(row["hit"]),
                                             winner=int(row["winner"]), tested=int(row["tested"]),
                                             simulations=0 if alias else int(row["simulations"])))
    a, b = pair
    delta_min = np.nan_to_num(b, nan=0.) - np.nan_to_num(a, nan=1.)
    delta_max = np.nan_to_num(b, nan=1.) - np.nan_to_num(a, nan=0.)
    for k, task in enumerate(lift):
        if not activated[task]:
            delta_min[:, k] = delta_max[:, k] = 0.
    report = dict(seeds=len(SEEDS), goals=len(lift), measured=int(np.isfinite(pair).sum()),
                  possible=int(pair.size), paired_observed=int(np.isfinite(a + b).sum()),
                  minimum_gain=float(delta_min.mean()), maximum_gain=float(delta_max.mean()))
    if np.isfinite(pair).all():
        report.update(base=float(a.mean()), alternative=float(b.mean()), **crossed(b-a))
    complete = np.isfinite(a+b)
    if complete.any():
        report.update(observed_base=float(a[complete].mean()), observed_alternative=float(b[complete].mean()))
    return csv_rows, report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["val", "test"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "analysis")
    ap.add_argument("--decide", action="store_true")
    args = ap.parse_args()
    phase = args.phase
    args.out.mkdir(exist_ok=True, parents=True)
    cases = {r["id"]: r for r in read(args.root / "design.json")["cases"]}
    routing, metrics = read_routing(args.root, phase, cases)
    control = extract_trials(args.root, phase, cases)
    coverage = extract_audit(args.root, phase, cases)
    for row in coverage:
        key = (row["seed"], row["arm"], row["mode"], row["task"], row["step"])
        if row["step"] == 0:
            evidence = args.root / f"{phase}_{key[0]}_{key[1]}_{key[2]}" / f"coverage_{key[3]:03}.npz"
            if evidence.exists():
                with np.load(evidence) as obj:
                    assert int(obj["hit"]) == row["terminal_coverage"], key
    # All fallback banks are physically identical and reuse the baseline.
    by_key = {(r["seed"], r["arm"], r["mode"], r["task"], r["step"]): r for r in coverage}
    activated = {r["task"]: bool(r["route"]) for r in routing}
    for r in list(coverage):
        if r["mode"] == "base" and not activated[r["task"]]:
            for mode in (("matched", "random") if phase == "val" else ("matched",)):
                k = (r["seed"], r["arm"], mode, r["task"], r["step"])
                if k not in by_key:
                    coverage.append(dict(r, mode=mode, simulations=0, cpu_s=0.))
    table(args.out / f"{phase}_routing.csv", routing)
    table(args.out / f"{phase}_trials.csv", control)
    table(args.out / f"{phase}_physics.csv", coverage)
    result = summary(control, [r for r in coverage if r["step"] == 0], metrics, phase)
    labels, exact = coverage_labels(args.root, phase, cases, routing)
    table(args.out / f"{phase}_coverage_labels.csv", labels)
    result["terminal_coverage_gate"] = exact
    import json
    (args.out / f"{phase}_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if phase == "test":
        near = lambda field, direction: next(
            (r for r in result[field] if r["arm"] == "L" and r["mode"] == "matched"
             and r["metric"] == "success" and r["direction"] == direction), None
        )
        lift = near("control", "lift")
        lower = near("control", "lower")
        fully_scored = exact["measured"] == exact["possible"] == 960
        replicated_controls = len(result["interactions"]) == 2
        if (lift and lower and fully_scored and replicated_controls
                and (lift["seeds"], lift["goals"], lower["seeds"], lower["goals"]) == (12, 160, 12, 160)):
            control_ok = lift["difference"] >= .05 and lift["lo"] > 0.
            receipt = args.root / "fallback_test_receipt.json"
            fallback = read(receipt) if receipt.exists() else {}
            lower_ok = (lower["lo_one_sided"] > -.03 and metrics["lower_false_route_upper_95"] < .03
                        and fallback.get("exact_success_and_timing", False))
            fallback_exact = fallback.get("exact_commands", False)
            coverage_ok = exact.get("difference", -1.) >= .10 and exact.get("lo", -1.) > 0.
            specific = len(result["interactions"]) == 2 and all(
                r["lo_bonferroni"] > 0. for r in result["interactions"]
            )
            freeze(args.root / "confirmation_decision.json", dict(lift=control_ok, lower=lower_ok,
                   coverage=coverage_ok, fallback_exact=fallback_exact,
                   recommend=control_ok and lower_ok and coverage_ok and fallback_exact,
                   h1_specific=specific))
    if args.decide:
        assert phase == "val"
        match = lambda r: r["direction"] == "lift" and r["arm"] == "L" and r["mode"] == "matched"
        success = next((r for r in result["control"] if match(r) and r["metric"] == "success"), None)
        coverage = exact
        complete = lambda r: r is not None and (r["seeds"], r["goals"]) == (len(SEEDS), 48)
        failures = []
        if metrics["lower_routed"]:
            failures.append("Lower goal activated the lift route")
        if complete(success) and success["difference"] <= 0.:
            failures.append("Lift success did not improve")
        if coverage["maximum_gain"] < .10:
            failures.append("Lift terminal coverage gain was below ten points")
        if not failures and not (complete(success) and coverage["minimum_gain"] >= .10):
            raise ValueError("Development still incomplete")
        decision = dict(advance=not failures, failures=failures, coverage_complete=coverage["measured"] == coverage["possible"],
                        success_complete=complete(success), coverage=coverage, success=success, route=metrics)
        freeze(args.root / "development_decision.json", decision)
        print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
