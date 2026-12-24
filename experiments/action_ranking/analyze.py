"""Paired rankings and physical regret with explicit task-level sampling units."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from experiments.pusht.design import digest, freeze, read
from .bank import ARMS, POOL, ROOT, SEEDS

OUT = Path("docs/mh_peira/action_ranking")
METRICS = ["latent", "encoded", "xyz", "encoded_xyz", "blend"]
COLS = [
    "rho",
    "concordance",
    "mean_cm",
    "terminal_cm",
    "regret_cm",
    "hit",
    "terminal_hit",
    "contact",
    "excess_cm",
    "dynamics_cm",
    "encoding_cm",
    "physical_regret_m2",
    "uniform_bound_m2",
    "span_bound_m2",
    "encoded_rho",
    "latent_rmse",
    "xyz_rmse_cm",
]


def positive_median(x):
    val = x[x > 0]
    assert len(val)
    return float(np.median(val))


def evaluate(split, save_scales=False):
    design = read(ROOT / "design.json")
    cases = [r for r in design["tasks"] if r["split"] == split]
    banks = []
    for row in cases:
        path = ROOT / f"bank_{row['id']:02d}.npz"
        with np.load(path) as b:
            positions = b["pos"]
            distance = np.linalg.norm(positions - b["target"], axis=-1)
            banks.append(
                dict(
                    dist=distance,
                    touch=b["touch"].mean(1),
                    xyz0=b["xyz0"],
                    target=b["target"],
                )
            )
    records = []
    scales = {}
    for key in design["checkpoints"]:
        with np.load(ROOT / f"{key}_{split}.npz") as d:
            score = d["scores"].astype(float)
            assert d["task"].tolist() == [t["id"] for t in cases]
            assert str(d["sha"]) == design["checkpoints"][key]["weight"]
        if save_scales:
            scales[key] = [positive_median(score[:, c, :POOL]) for c in [0, 2]]
        else:
            scales[key] = read(ROOT / "selection.json")["scales"][key]
        u, v = scales[key]
        for (
            row,
            b,
            (
                pred,
                enc,
                xyz,
                enc_xyz,
                latent_error,
                pred_xyz_err,
                enc_xyz_err,
                physical_to_decoded_goal,
            ),
        ) in zip(cases, banks, score, strict=True):
            for subset, sl in [
                ("common", slice(0, POOL)),
                ("expert-inclusive", slice(None)),
            ]:
                dist = b["dist"][sl]
                err = dist[:, -1]
                ref = err.argmin()
                obj = err**2
                best = obj[ref]
                for metric, values in zip(
                    METRICS,
                    [pred, enc, xyz, enc_xyz, 0.5 * (pred / u + xyz / v)],
                    strict=True,
                ):
                    values = values[sl]
                    j = values.argmin()
                    true_scores = {
                        "latent": enc,
                        "encoded": enc,
                        "xyz": enc_xyz,
                        "encoded_xyz": enc_xyz,
                        "blend": 0.5 * (enc / u + enc_xyz / v),
                    }
                    ev = true_scores[metric][sl]
                    enc_choice = ev.argmin()
                    rv = rankdata(values)
                    rj = rankdata(obj)
                    rho = rank_correlation(rv, rj)
                    diffs = (values[:, None] - values) * (obj[:, None] - obj)
                    m = np.triu_indices(len(values), 1)
                    legal = (obj[:, None] - obj)[m] != 0
                    pairs = diffs[m][legal]
                    concordance = (
                        np.mean((pairs > 0) + 0.5 * (pairs == 0))
                        if len(pairs)
                        else np.nan
                    )
                    d = values - ev
                    assert values[j] <= values[enc_choice]
                    assert ev[j] - ev[enc_choice] <= np.ptp(d) + 1e-9
                    # Geometry margin and model error measured at a fixed diagnostic scale.
                    slope = max(1e-12, np.std(ev) / max(1e-12, np.std(obj)))
                    delta = (values / slope) - obj
                    regret = obj[j] - best
                    assert regret <= np.ptp(delta) + 1e-8
                    baseline = np.linalg.norm(b["xyz0"] - b["target"])
                    records.append(
                        dict(
                            seed=int(key[:4]),
                            arm=key[-1],
                            task=row["id"],
                            direction=row["direction"],
                            subset=subset,
                            score=metric,
                            selected=int(j),
                            rho=rho,
                            concordance=concordance,
                            mean_cm=100 * err.mean(),
                            terminal_cm=100 * err[j],
                            regret_cm=100 * (err[j] - err[ref]),
                            hit=bool(dist[j].min() <= 0.04),
                            terminal_hit=bool(err[j] <= 0.04),
                            contact=b["touch"][j],
                            best_cm=100 * err[ref],
                            oracle_hit=bool(dist.min() <= 0.04),
                            terminal_oracle_hit=bool(err[ref] <= 0.04),
                            uniform_hit=np.mean(dist.min(1) <= 0.04),
                            expert_cm=b["dist"][POOL, -1] * 100,
                            initial_cm=100 * baseline,
                            excess_cm=100 * (err[ref] - baseline),
                            encoding_cm=100 * (err[enc_choice] - err[ref]),
                            dynamics_cm=100 * (err[j] - err[enc_choice]),
                            physical_regret_m2=regret,
                            uniform_bound_m2=2 * np.max(np.abs(delta - np.mean(delta))),
                            span_bound_m2=np.ptp(delta),
                            encoded_rho=rank_correlation(rv, rankdata(ev)),
                            latent_rmse=np.sqrt(latent_error[sl].mean()),
                            xyz_rmse_cm=100
                            * np.sqrt(
                                (
                                    enc_xyz_err
                                    if metric in ("encoded", "encoded_xyz")
                                    else pred_xyz_err
                                )[sl].mean()
                            ),
                            true_xyz_to_decoded_goal_cm=100
                            * np.sqrt(physical_to_decoded_goal[sl][j]),
                        )
                    )
    df = pd.DataFrame(records)
    df.to_csv(OUT / f"ranking_{split}.csv", index=False, float_format="%.10g")
    if save_scales:
        val = df.query("subset=='common' and arm in ['A','L']")
        criterion = val.groupby("score").regret_cm.mean()
        choice = min(("xyz", "blend"), key=lambda x: criterion[x])
        freeze(
            ROOT / "selection.json",
            dict(
                choice=choice,
                scales=scales,
                regret_cm=criterion.to_dict(),
                validation_sha=digest(OUT / "ranking_val.csv"),
            ),
        )
        print("Selection", choice, criterion.to_dict(), flush=True)
    return df


def rank_correlation(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan


def cross(v):
    n, t = v.shape
    rng = np.random.default_rng(24681)
    i = rng.integers(n, size=(10000, n))
    j = rng.integers(t, size=(10000, t))
    w = np.stack([(i == k).sum(1) for k in range(n)], axis=1)
    u = np.stack([(j == k).sum(1) for k in range(t)], axis=1)
    denom = ((w @ np.isfinite(v)) * u).sum(1)
    sums = ((w @ np.nan_to_num(v)) * u).sum(1)
    good = denom > 0
    a, b = (
        np.percentile(sums[good] / denom[good], [2.5, 97.5])
        if good.any()
        else (np.nan, np.nan)
    )
    return dict(
        mean=np.nanmean(v) if np.isfinite(v).any() else np.nan,
        lo=a,
        hi=b,
        n=int(np.isfinite(v).sum()),
        seeds=n,
        goals=t,
    )


def summarize(df, results, cols, comparisons, group):
    for name, z in [("all", df), *df.groupby("direction")]:
        for m in cols:
            layers = {
                k: d.pivot(index="seed", columns="task", values=m).to_numpy(dtype=float)
                for k, d in z.groupby("key")
            }
            for k, v in layers.items():
                results.append(
                    dict(group=group, direction=name, metric=m, contrast=k, **cross(v))
                )
            for label, terms in comparisons.items():
                v = sum(factor * layers[k] for k, factor in terms)
                results.append(
                    dict(
                        group=group,
                        direction=name,
                        metric=m,
                        contrast=label,
                        **cross(v),
                    )
                )


def statistics():
    df = pd.read_csv(OUT / "ranking_test.csv")
    choice = read(ROOT / "selection.json")["choice"]
    df["key"] = df.arm + "_" + df.score
    rows = []
    comparisons = {
        "L-A latent": [("L_latent", 1), ("A_latent", -1)],
        "L-C latent": [("L_latent", 1), ("C_latent", -1)],
        "L-A encoded": [("L_encoded", 1), ("A_encoded", -1)],
        "L selected-latent": [("L_" + choice, 1), ("L_latent", -1)],
        "A selected-latent": [("A_" + choice, 1), ("A_latent", -1)],
    }
    for subset, v in df.groupby("subset"):
        summarize(v, rows, COLS, comparisons, subset)
    pd.DataFrame(rows).to_csv(
        OUT / "ranking_stats.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "stats":
        statistics()
    else:
        evaluate(sys.argv[1], save_scales=sys.argv[1] == "val")
