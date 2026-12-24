"""Recompute manuscript numbers and enforce complete paired support."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("docs/mh_peira/conditional")
E = ROOT / "evidence"
GPU = "GPU-3a4cdf66-9523-d76b-aa55-817e4655cc7d"
CORE = ["SV", "H1", "CPA", "HistoryShuffle", "Slow", "PairShuffle"]


def read(path):
    return json.loads(path.read_text())


def write(frame, name):
    frame.to_csv(E / (name + ".csv"), index=False, float_format="%.10g")


def boot(d):
    x = np.array(d, dtype=float)
    draw = np.random.default_rng(24680).choice(x, (10000, len(x))).mean(-1)
    return dict(
        delta=x.mean(),
        lo=np.quantile(draw, 0.025),
        hi=np.quantile(draw, 0.975),
        lower_one=np.quantile(draw, 0.05),
        n=len(x),
        wins=int((x > 0).sum()),
    )


def contact():
    from experiments.linear_dynamics.env import (
        generate,
        observation_mixing,
        DynamicsConfig,
    )

    def load(key):
        return pd.concat([pd.read_csv(f) for f in sorted((E / key).glob("*.csv"))])

    a, b = load("confirm"), load("device/confirm")
    key = ["case", "seed", "method", "step"]
    assert (
        len(a) == 4640
        and not a.duplicated(key).any()
        and set(a.seed) == set(range(5200, 5220))
    )
    assert a.groupby(["case", "step", "method"]).size().eq(20).all()
    assert (
        a["split"].eq("test").all()
        and np.isfinite(a.select_dtypes("number")).all().all()
    )
    a0, b0 = a.set_index(key), b.set_index(key)
    diff = (
        (a0.loc[b0.index].select_dtypes("number") - b0.select_dtypes("number"))
        .drop(columns="seconds")
        .abs()
    )
    assert len(diff) == 4000 and diff.joint.sum() == 0
    print("CPU/GPU max", diff.max().to_dict())
    x = a.query("step==600").copy()
    out = []
    for name, g in x.groupby("case"):
        for metric in [
            "obj",
            "arm",
            "pred1",
            "pred5",
            "joint",
            "geometry",
            "rank",
            "jagged",
        ]:
            v = g.pivot(index="seed", columns="method", values=metric)
            for method in v.columns.drop("CPA"):
                out.append(
                    dict(
                        case=name,
                        metric=metric,
                        control=method,
                        **boot(v.CPA - v[method]),
                    )
                )
    out = pd.DataFrame(out)
    write(out, "contact_effects")
    print(
        out.query("case=='scarce' and (control=='H1' or metric=='obj')")
        .round(5)
        .to_string(index=False)
    )
    cols = [
        "arm",
        "obj",
        "joint",
        "pred1",
        "pred5",
        "geometry",
        "rank",
        "jagged",
        "projected",
        "contact",
    ]
    write(x.groupby(["case", "method"])[cols].mean().reset_index(), "contact_means")
    primary = out.query("case=='scarce'")
    obj = primary.query("metric=='obj' and control in ['H1','HistoryShuffle','SV']")
    safe = primary.query("metric=='arm' and control=='H1'").lower_one.item()
    joint = out.query("metric=='joint' and control=='H1'").set_index("case").delta
    decision = dict(
        object=bool((obj.lo > 0).all() and len(obj) == 3),
        arm=bool(safe > -0.05),
        joint=bool(joint.scarce >= 0),
        higher_k=bool(min(joint.joint, joint.easy) >= -0.05),
    )
    decision["scale"] = all(decision.values())
    (E / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    # Finite target spectrum. The bound allows even a linear decoder fitted on the test set.
    frontier = []
    for r in x.query("case=='scarce' and method=='H1'").itertuples():
        d = generate(
            r.seed + 3000000,
            12,
            129,
            radius=r.radius,
            mixing=observation_mixing(r.seed),
            config=DynamicsConfig(burnin=256),
        )
        C = np.corrcoef(d["states"][:, :, :4].reshape(-1, 4).T)
        bound = np.linalg.eigvalsh(C)[1:].sum() / 2
        frontier.append(
            dict(
                seed=r.seed,
                bound=bound,
                H1_arm=r.arm,
                max_obj_given_arm=bound - r.arm + 0.05,
            )
        )
    bounds = pd.DataFrame(frontier)
    z = x.query("case=='scarce'").merge(bounds, on="seed")
    assert (z.arm + z.obj <= z.bound + 1e-6).all()
    write(bounds, "capacity")
    print("capacity", bounds.mean().to_dict())
    rows = []
    bank = read(ROOT.parent / "final_gate_evidence/BANK_FROZEN.json")
    for f in sorted((E / "restart").glob("*.json")):
        rec = read(f)
        assert rec["bank"] == bank["bank_sha256"] and rec["gpu"]["cuda_uuid"] == GPU
        assert [v["seed"] for v in rec["rows"]] == bank["eligible_seeds"]
        for row in rec["rows"]:
            val = row.pop("validation")
            assert val[0]["object_r2"] < 0.70 and val[0]["arm_r2"] >= 0.70
            ok = [min(v["object_r2"], v["arm_r2"]) >= 0.7 for v in val]
            first = next(
                (v["step"] for v, i, j in zip(val[1:], ok, ok[1:]) if i and j), None
            )
            assert first == row["step"]
            rows.append(dict(method=f.stem, **row))
    rest = pd.DataFrame(rows)
    write(rest, "donors")
    print(rest.groupby("method")[["obj", "arm", "joint", "geometry", "pred5"]].mean())
    print(
        "donor delta",
        boot(
            rest.query("method=='CPA'").obj.values
            - rest.query("method=='H1'").obj.values
        ),
    )


def visual():
    groups = []
    for f in sorted((E / "visual").glob("*/*.json")):
        rec = read(f)
        assert rec["gpu"]["cuda_uuid"] == GPU and len(rec["logs"]) == 64
        flat = {
            stage + "_" + k: v
            for stage, g in rec["scores"].items()
            for k, v in g.items()
        }
        groups.append(
            dict(task=rec["task"], method=rec["arm"], seed=rec["seed"], **flat)
        )
    x = pd.DataFrame(groups)
    assert len(x) == 48 and x.groupby(["task", "method"]).seed.nunique().eq(3).all()
    assert x.groupby(["task", "seed"]).encoder_obj.nunique().eq(1).all()
    write(x, "visual_scores")
    print(
        x.groupby(["task", "method"])[
            ["projected_obj", "rollout_obj", "projected_arm", "rollout_arm"]
        ]
        .mean()
        .round(4)
        .to_string()
    )
    motion = []
    for f in sorted((E / "visual").glob("*/*.motion")):
        d = read(f)
        assert d["max_score_diff"] == 0 and len(d["errors"]) == 2
        for factor, values in d["errors"].items():
            assert len(values) == 24 and np.isfinite(values).all()
            for i, v in enumerate(values):
                motion.append(
                    dict(
                        seed=d["seed"],
                        task=d["task"],
                        method=d["arm"],
                        factor=factor,
                        route=i,
                        error=v,
                    )
                )
    assert motion, "Missing motion audit"
    frame = pd.DataFrame(motion)
    assert (
        len(frame) == 1152
        and not frame.duplicated(["seed", "task", "method", "factor", "route"]).any()
    )
    write(frame, "motion")
    print(frame.groupby(["method", "factor"]).error.mean().unstack())


def crossed(a, b=None):
    rng = np.random.default_rng(24681)
    n = len(a)
    s = rng.multinomial(n, np.full(n, 1 / n), 10000) / n

    def draw(x):
        m = x.shape[1]
        w = rng.multinomial(m, np.full(m, 1 / m), 10000) / m
        return np.einsum("bi,ij,bj->b", s, x, w, optimize=True)

    draws = draw(a)
    if b is not None:
        draws = (draws + draw(b)) / 2
    return dict(
        delta=a.mean() if b is None else (a.mean() + b.mean()) / 2,
        lo=np.quantile(draws, 0.025),
        hi=np.quantile(draws, 0.975),
    )


def control():
    root = E / "control"
    cases = read(root / "cases_4300.json")
    assert len({c["ep"] for c in cases}) == 32
    rows, rank = [], []
    for seed in range(4300, 4303):
        assert read(root / f"cases_{seed}.json") == cases
        for method in CORE:
            key = f"{seed}_{method}"
            for r in read(root / (key + ".json")):
                rank.append(dict(seed=seed, method=method, **r))
            for mode in ("base", "matched"):
                with np.load(root / f"cpa_{key}_{mode}/trial.npz") as data:
                    assert (
                        data["egl"] == 0
                        and str(data["uuid"]) == GPU
                        and not data["reused"].any()
                    )
                    assert list(data["tasks"]) == [r["id"] for r in cases]
                    d = np.linalg.norm(data["tr"] - data["goal"][:, None], axis=-1)
                    first = np.where((d <= 0.04).any(1), 1 + (d <= 0.04).argmax(1), 0)
                    assert np.array_equal(first, data["hit_time"])
                    steps = np.where(first, first, 50)
                    assert (np.isfinite(d) == (np.arange(50) < steps[:, None])).all()
                    assert np.array_equal(data["work"], 1280 * ((steps + 4) // 5))
                    for i, c in enumerate(cases):
                        rows.append(
                            dict(
                                method=method,
                                mode=mode,
                                seed=seed,
                                goal=c["id"],
                                direction=c["direction"],
                                hit=int(first[i] > 0),
                                first=first[i],
                                route=int(data["route"][i]),
                                work=data["work"][i],
                                distance_cm=100 * d[i, steps[i] - 1],
                            )
                        )
    df = pd.DataFrame(rows)
    rk = pd.DataFrame(rank)
    assert len(df) == 1152 and len(rk) == 432
    write(df, "trials")
    write(rk, "ranking")
    print("scores", df.work.sum())
    print(df.groupby(["method", "mode", "direction"]).hit.sum().unstack())
    print(rk.groupby("method")[["observed", "predicted"]].mean())
    # Paired action choice, decision regret and planner interactions. Bank and
    # live tasks have different IDs and must never be paired to each other.
    assert rk.groupby("task").direction.nunique().eq(1).all()
    assert rk.groupby("task").best_cm.nunique().eq(1).all()
    assert rk.groupby("direction").task.nunique().eq(12).all()
    assert (rk.query("task<12").direction == "lift").all()
    decisions, interactions = [], []
    for ref in CORE:
        if ref == "CPA":
            continue
        for direction in ["lift", "lower"]:
            bank = rk[rk.direction == direction].pivot(
                index=["seed", "task"],
                columns="method",
                values=["predicted", "predicted_choice"],
            )
            assert len(bank) == 36 and not bank.isna().any().any()
            changed = bank.predicted_choice.CPA != bank.predicted_choice[ref]
            regret = bank.predicted.CPA - bank.predicted[ref]
            assert (regret[~changed] == 0).all()
            decisions.append(
                dict(
                    control=ref,
                    direction=direction,
                    changed=int(changed.sum()),
                    better=int((regret < 0).sum()),
                    worse=int((regret > 0).sum()),
                    delta_cm=regret.mean(),
                )
            )
            live = df[df.direction == direction].pivot(
                index=["seed", "goal"], columns=["mode", "method"], values="hit"
            )
            assert len(live) == 48 and not live.isna().any().any()
            routed = live.matched.CPA - live.matched[ref]
            standard = live.base.CPA - live.base[ref]
            interactions.append(
                dict(
                    control=ref,
                    direction=direction,
                    only_CPA=int((routed > 0).sum()),
                    only_reference=int((routed < 0).sum()),
                    both=int((live.matched.CPA * live.matched[ref]).sum()),
                    neither=int(
                        ((1 - live.matched.CPA) * (1 - live.matched[ref])).sum()
                    ),
                    different_goals=int(
                        (routed != 0).groupby(level="goal").any().sum()
                    ),
                    **crossed(100 * (routed - standard).unstack().to_numpy()),
                )
            )
    write(pd.DataFrame(decisions), "choices")
    write(pd.DataFrame(interactions), "interactions")
    effects = []
    for ctrl in CORE:
        if ctrl == "CPA":
            continue
        for mode in ["base", "matched"]:
            part = df[df["mode"] == mode]
            contrasts = []
            for direction in ["lift", "lower"]:
                tab = part[part.direction == direction].pivot(
                    index="seed", columns=["method", "goal"], values="hit"
                )
                delta = 100 * (tab.CPA - tab[ctrl]).to_numpy()
                contrasts.append(delta)
                effects.append(
                    dict(control=ctrl, mode=mode, metric=direction, **crossed(delta))
                )
            effects.append(
                dict(control=ctrl, mode=mode, metric="balanced", **crossed(*contrasts))
            )
        for metric in ["observed", "predicted"]:
            tab = rk.pivot(index="seed", columns=["method", "task"], values=metric)
            delta = (tab.CPA - tab[ctrl]).to_numpy()
            effects.append(
                dict(
                    control=ctrl,
                    mode="bank",
                    metric=metric,
                    **crossed(delta[:, :12], delta[:, 12:]),
                )
            )
    effects = pd.DataFrame(effects)
    write(effects, "control_effects")
    print(
        effects.query(
            "control in ['H1','HistoryShuffle','SV'] and metric in ['balanced','predicted','lift']"
        ).round(3)
    )


if __name__ == "__main__":
    contact()
    visual()
    control()
