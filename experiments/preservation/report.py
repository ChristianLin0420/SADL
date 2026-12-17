"""Read-only validation of receipts and paired analyses of the frozen comparisons."""

import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from .study import CORE, FULL, GRID
from experiments.linear_dynamics.run_final_gate import canonical_hash

ROOT = Path("docs/mh_peira/conditional/preservation")
E = ROOT / "evidence"
UUID = "GPU-3a4cdf66-9523-d76b-aa55-817e4655cc7d"


def read(f):
    return json.loads(f.read_text())


def save(df, key):
    df.to_csv(E / (key + ".csv"), index=False, float_format="%.10g")


def draws(diff):
    d = np.asarray(diff)
    assert len(d) > 1 and np.isfinite(d).all()
    u = np.random.default_rng(24680).choice(d, (10000, len(d))).mean(1)
    return dict(
        n=len(d),
        delta=d.mean(),
        lo=np.quantile(u, 0.025),
        hi=np.quantile(u, 0.975),
        lo99=np.quantile(u, 0.005),
        hi99=np.quantile(u, 0.995),
        lower=np.quantile(u, 0.05),
        wins=int((d > 0).sum()),
    )


def ingest():
    rows, curves = [], []
    for line in (E / "frozen.sha256").read_text().splitlines():
        sha, path = line.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path
    for d in sorted((E / "raw").iterdir()):
        name = d.name
        receipt = read(d / "receipt.json")
        gpu = receipt["device"]
        assert gpu["cuda_uuid"] == UUID and gpu["physical_gpu"] == 0
        seeds = receipt["seeds"]
        donor = name in ("fresh", "archive")
        if donor:
            bank = read(
                E / "fresh/BANK_FROZEN.json"
                if name == "fresh"
                else ROOT.parent.parent / "final_gate_evidence/BANK_FROZEN.json"
            )
            assert (
                seeds == bank["eligible_seeds"]
                and receipt["bank"] == bank["bank_sha256"]
            )
            if name == "fresh":
                assert bank.pop("bank_sha256") == canonical_hash(bank)
                assert bank["expected_seeds"] == list(range(6000, 6200))
                for r in bank["entries"]:
                    assert r["eligible"] == (
                        r["initial_validation"]["object_r2"] >= 0.7
                        and all(
                            v["object_r2"] < 0.7 <= v["arm_r2"]
                            for v in r["final_validations"]
                        )
                    )
        else:
            assert seeds == list(
                range(5400, 5408) if name == "pilot" else range(5500, 5540)
            )
        assert receipt["split"] == ("validation" if name == "pilot" else "test")
        assert np.array_equal(
            np.sum(np.array(receipt["scores"]) > np.array(receipt["cutoff"]), 1),
            receipt["rank"],
        )
        paths = sorted(d.glob("*.npy"))
        if name != "pilot":
            assert {p.stem for p in paths} == set(FULL if name == "scarce" else CORE)
        else:
            assert len(paths) == 11
        for p in paths:
            v = read(p.with_suffix(".json"))
            assert np.isfinite(np.load(p)).all()
            assert v["start"] == receipt["teacher"] and len(v["metrics"]) == len(seeds)
            if name != "pilot":
                assert v["epsilon"] == 0.03
            if donor:
                assert tuple(r["step"] for r in v["curves"]) == GRID
            for i, (s, m) in enumerate(zip(seeds, v["metrics"])):
                assert m["composed_arm"] >= m["certificate"] - 1e-8
                z = dict(case=name, seed=s, method=p.stem)
                series = []
                for q in v["curves"]:
                    arm, obj = q["arm"][i], q["obj"][i]
                    point = dict(
                        **z,
                        step=q["step"],
                        arm=arm,
                        obj=obj,
                        dual=q["dual"][i],
                        score=q["error"][i],
                        deficit=max(0, 0.70 - min(arm, obj)),
                        joint=int(min(arm, obj) >= 0.70)
                    )
                    series.append(point)
                    curves.append(point)
                entry = dict(
                    **z,
                    **m,
                    cca_rank=receipt["rank"][i],
                    steps=v["steps"],
                    seconds=v["seconds"],
                    peak_mib=v["peak_mib"],
                    violation=v["violation"][i],
                    final_train=point["score"],
                    exceeded=int(m["heldout"] > v["epsilon"])
                )
                if donor:
                    assert series[0]["obj"] < 0.7 <= series[0]["arm"]
                    r = next(
                        (
                            b["step"]
                            for a, b in zip(series, series[1:])
                            if a["joint"] and b["joint"]
                        ),
                        None,
                    )
                    pts = [q for q in series if q["step"] <= 100]
                    entry.update(
                        deficit=np.trapezoid(
                            [q["deficit"] for q in pts], [q["step"] for q in pts]
                        )
                        / 100,
                        confirmed=int(r is not None),
                        confirmed100=int(r is not None and r <= 100),
                        confirmation_step=r,
                        arm_lost=int(min(q["arm"] for q in series) < 0.7),
                        final_validation=point["joint"],
                    )
                else:
                    assert max(abs(m[k] - point[k]) for k in ("obj", "arm")) < 1e-4
                rows.append(entry)
    df, c = pd.DataFrame(rows), pd.DataFrame(curves)
    assert len(df) == 88 + 40 * (12 + 3 * 6) + (68 + 40) * 6
    assert (
        c.query("step==0")
        .groupby(["case", "seed"])[["arm", "obj"]]
        .nunique()
        .max()
        .max()
        == 1
    )
    save(df, "endpoints")
    save(c, "curves")
    means = df.drop(columns="seed").groupby(["case", "method"]).mean().reset_index()
    save(means, "means")
    print(
        means.query("case=='scarce'")[
            [
                "method",
                "obj",
                "arm",
                "joint",
                "pred5",
                "geometry",
                "rank",
                "heldout",
                "exceeded",
                "teacher_arm",
                "composed_arm",
                "certificate",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        means.query("case in ['archive','fresh']")[
            [
                "case",
                "method",
                "obj",
                "arm",
                "joint",
                "deficit",
                "confirmed100",
                "confirmed",
                "arm_lost",
                "final_validation",
                "pred5",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    return df


def effects(df):
    effects = []
    for case, g in pd.concat(
        [
            df.query("case!='pilot'"),
            pd.read_csv(E / "independent.csv").assign(case="independent"),
        ]
    ).groupby("case"):
        for key in (
            "arm",
            "obj",
            "pred5",
            "geometry",
            "joint",
            "deficit",
            "confirmed100",
            "arm_lost",
            "obj_ridge1",
            "rank",
            "jagged",
        ):
            a = g.pivot(index="seed", columns="method", values=key)
            if a.isna().all().all():
                continue
            for ref in a.columns.drop("KeepCPA"):
                effects.append(
                    dict(case=case, metric=key, ref=ref, **draws(a.KeepCPA - a[ref]))
                )
            effects.append(
                dict(
                    case=case,
                    metric=key,
                    ref="interaction",
                    **draws((a.KeepCPA - a.KeepH1) - (a.CPA - a.H1))
                )
            )
    fx = pd.DataFrame(effects)
    save(fx, "effects")
    print(
        fx.query(
            "(case=='scarce' and (metric=='obj' or ref=='H1')) or (case=='fresh' and metric=='deficit') or (case=='independent' and metric=='obj' and ref in ['H1','All'])"
        )
        .round(5)
        .to_string(index=False)
    )

    def score(c, key, ref="H1", metric="delta"):
        return fx.query("case==@c and metric==@key and ref==@ref")[metric].item()

    checks = dict(
        specificity=all(
            score("scarce", "obj", ref, "lo99") > 0
            for ref in ["H1", "SV", "KeepH1", "KeepShuffle", "Shuffle"]
        ),
        practical=score("scarce", "obj") >= 0.10,
        arm=score("scarce", "arm", "H1", "lower") > -0.05,
        joint=score("scarce", "joint") >= 0,
        high_capacity=min(score(c, "joint") for c in ["joint", "easy"]) >= -0.05,
        prediction=score("scarce", "pred5") > 0,
    )
    checks["synthetic_pass"] = all(checks.values())
    checks["fresh_speed_supported"] = score("fresh", "deficit", "KeepH1", "hi") < 0
    checks["visual_training_authorized"] = False
    (E / "decision.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks)


if __name__ == "__main__":
    effects(ingest())
