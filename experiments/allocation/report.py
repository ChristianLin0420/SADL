"""Strictly paired inference, hardware and completeness checks, and frozen verdict."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
from .design import D, E, read

POL = read(D / "policy.json")
C = "CheckCPA"
ENVS = ("scarce", "joint", "easy", "background")
BANKS = ("archive", "fresh")


def save(df, name):
    df.to_csv(E / (name + ".csv"), index=False, float_format="%.10g")


def risk(x, n):
    return 1.0 if x == n else float(beta.ppf(0.95, x + 1, n - x))


def interval(diff):
    d = np.asarray(diff, dtype=float)
    assert len(d) > 1 and np.isfinite(d).all()
    u = np.random.default_rng(24680).choice(d, (10000, len(d))).mean(1)
    lo, hi, lo99, hi99, lower, sim, upper = np.quantile(
        u, [0.025, 0.975, 0.005, 0.995, 0.05, 0.025 / 7, 1 - 0.025 / 7]
    )
    return dict(
        n=len(d),
        delta=d.mean(),
        lo=lo,
        hi=hi,
        lo99=lo99,
        hi99=hi99,
        lower=lower,
        sim=sim,
        sim_hi=upper,
        wins=int((d > 0).sum()),
        p05=np.quantile(d, 0.05),
        p95=np.quantile(d, 0.95),
    )


def ingest(cases):
    for line in (E / "compatible.sha256").read_text().splitlines():
        sha, path = line.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path
    rows, curves = [], []
    for case in cases:
        folder = E / "raw" / case
        r = read(folder / "receipt.json")
        dev = r["device"]
        assert (
            dev["physical_gpu"] == 0
            and dev["cuda_uuid"] == read(E / "reference.json")["device"]["cuda_uuid"]
        )
        assert r["part"] == ("test" if case in ENVS + BANKS else "validation")
        if case in BANKS:
            path = (
                D.parent / "preservation/evidence/fresh/BANK_FROZEN.json"
                if case == "fresh"
                else D.parents[1] / "final_gate_evidence/BANK_FROZEN.json"
            )
            b = read(path)
            assert b["eligible_seeds"] == r["seeds"] and b["bank_sha256"] == r["bank"]
        else:
            lo, n = dict(pilot=(7000, 16), buffered=(7000, 16), cal=(8100, 32)).get(
                case, (7200, POL["n"])
            )
            assert r["seeds"] == list(range(lo, lo + n))
        assert r["eps"] == (0.03 if case in ("pilot", "cal") else POL["eps"])
        assert np.array_equal((np.array(r["corr"]) > r["cutoff"]).sum(1), r["rank"])
        assert {p.stem for p in folder.glob("*.npz")} == set(r["methods"])
        for m in r["methods"]:
            v = read(folder / (m + ".json"))
            ids = r["seeds"]
            if case in BANKS and m == "All":
                rec = read(folder / "recovery.json")
                assert (
                    rec["device"]["cuda_uuid"] == dev["cuda_uuid"]
                    and rec["seeds"] == ids
                )
                assert np.array_equal(
                    np.max(rec["initial"], axis=1) <= POL["eps"], rec["eligible"]
                )
                ids = [s for s, ok in zip(ids, rec["eligible"]) if ok]
            assert v.get("seeds", ids) == ids
            assert r["start"] == v["start"] and len(v["metrics"]) == len(ids)
            with np.load(folder / (m + ".npz")) as f:
                assert all(np.isfinite(f[k]).all() for k in f.files)
            for j, (s, meas) in enumerate(zip(ids, v["metrics"])):
                key = dict(case=case, method=m, seed=s)
                seq = []
                for point in v["curves"]:
                    h = {k: (u[j] if k != "step" else u) for k, u in point.items()}
                    low = min(h["arm"], h["obj"])
                    z = dict(
                        **key, **h, deficit=max(0, 0.7 - low), joint=int(low >= 0.7)
                    )
                    assert z["cpa_rho"] <= z["cpa_top"] + 1e-7
                    seq.append(z)
                    curves.append(z)
                assert seq[-1]["step"] == v["steps"]
                assert all(
                    np.isfinite(meas[k])
                    for k in (
                        "arm",
                        "obj",
                        "pred5",
                        "held",
                        "geometry",
                        "rank",
                        "train",
                    )
                )
                if "max_train" in meas:
                    assert meas["max_train"] <= r["eps"] and meas["train"] <= r["eps"]
                entry = dict(
                    **key,
                    **meas,
                    cca=r["rank"][r["seeds"].index(s)],
                    swap=r["swap_rank"][r["seeds"].index(s)],
                    condition=r["condition"][r["seeds"].index(s)],
                    failed=int(meas["held"] > 0.03 or meas.get("stalled", 0)),
                    steps=v["steps"],
                    seconds=v["seconds"],
                    peak=v["peak_mib"],
                    budget=v.get("budget", r["eps"])
                )
                if case in BANKS:
                    assert seq[0]["obj"] < 0.7 <= seq[0]["arm"]
                    when = next(
                        (
                            b["step"]
                            for a, b in zip(seq, seq[1:])
                            if a["joint"] and b["joint"]
                        ),
                        None,
                    )
                    pts = [p for p in seq if p["step"] <= 100]
                    entry.update(
                        deficit=np.trapezoid(
                            [p["deficit"] for p in pts], [p["step"] for p in pts]
                        )
                        / 100,
                        confirmed=int(when is not None),
                        when=when,
                        lost=int(min(p["arm"] for p in seq) < 0.7),
                    )
                else:
                    assert (
                        np.max([abs(meas[k] - seq[-1][k]) for k in ("arm", "obj")])
                        < 0.001
                    )
                rows.append(entry)
    df, c = pd.DataFrame(rows), pd.DataFrame(curves)
    assert (
        c.query("step==0")
        .groupby(["case", "seed"])[["arm", "obj"]]
        .nunique()
        .max()
        .max()
        == 1
    )
    return df, c


def paired(df):
    rows = []
    for case, d in df.groupby("case"):
        if case not in ENVS + BANKS:
            continue
        for metric in [
            "arm",
            "obj",
            "joint",
            "pred5",
            "geometry",
            "rank",
            "held",
            "jagged",
            "miss",
            "hit",
        ] + (["deficit", "confirmed"] if case in BANKS else []):
            x = d.pivot(index="seed", columns="method", values=metric)
            for m in x:
                if m == C:
                    continue
                diff = x[C] - x[m]
                if metric in ("hit", "miss") or (m == "All" and case in BANKS):
                    diff = diff.dropna()
                rows.append(dict(case=case, metric=metric, ref=m, **interval(diff)))
            if case == "scarce":
                for tag, diff in dict(
                    checked_residual=x.CheckResCPA - x.CheckCPA,
                    dual_residual=x.DualTightResCPA - x.DualTightCPA,
                    solver_residual=x.CheckResCPA - x.DualTightResCPA,
                    solver_h1=x.CheckH1 - x.DualTightH1,
                    interaction=(x.CheckResCPA - x.CheckCPA)
                    - (x.DualTightResCPA - x.DualTightCPA),
                    res_history=x.CheckResCPA - x.CheckResShuffle,
                    res_h1=x.CheckResCPA - x.CheckResH1,
                    exact=x.ExactCPA - x.ExactH1,
                    unguarded=x.CPA - x.H1,
                ).items():
                    rows.append(
                        dict(
                            case="ablation",
                            metric=metric,
                            ref=tag,
                            **interval(diff.dropna())
                        )
                    )
    return pd.DataFrame(rows)


def compare(df):
    sub = df[df.case == "scarce"]
    metrics = ["arm", "obj", "pred5", "geometry"]
    results = []
    for kind in ("weights", "discrete"):
        for floor, policies in POL[kind].items():
            for label, w in policies.items():
                row = dict(
                    kind=kind,
                    floor=float(floor),
                    policy=label,
                    supported=int(w is not None),
                )
                if w is not None:
                    if isinstance(w, str):
                        w = {w: 1}
                    assert min(w.values()) >= 0 and abs(sum(w.values()) - 1) < 1e-10
                    for k in metrics:
                        x = sub.pivot(index="seed", columns="method", values=k)
                        v = sum(x[m] * a for m, a in w.items())
                        est = interval(v)
                        row.update(
                            {k: v.mean(), k + "_lo": est["lo"], k + "_hi": est["hi"]}
                        )
                        q = policies["candidate"]
                        if q is not None:
                            if isinstance(q, str):
                                q = {q: 1}
                            diff = sum(x[m] * a for m, a in q.items()) - v
                            z = interval(diff)
                            row.update(
                                {
                                    k + "_d": z["delta"],
                                    k + "_l": z["sim"],
                                    k + "_h": z["sim_hi"],
                                }
                            )
                results.append(row)
    return pd.DataFrame(results)


def audit_report():
    audit = pd.read_csv(E / "audit.csv")
    rows = []
    for fit, g in audit.groupby("fit"):
        for metric in ("arm", "obj", "slack", "joint", "noise"):
            t = g.pivot(index="seed", columns="method", values=metric)
            assert len(t) == POL["n"]
            for m in t:
                rows.append(
                    dict(
                        fit=fit,
                        metric=metric,
                        ref=m,
                        mean=t[m].mean(),
                        **interval(t[C] - t[m])
                    )
                )
    return pd.DataFrame(rows)


def main():
    df, c = ingest(("pilot", "cal", "buffered") + ENVS + BANKS)
    bad_starts = []
    for case in BANKS:
        rec = read(E / "raw" / case / "recovery.json")
        for s, ok, t in zip(rec["seeds"], rec["eligible"], rec["initial"]):
            if not ok:
                bad_starts.append(
                    dict(case=case, method="All", seed=s, initial=max(t), failed=1)
                )
    save(pd.DataFrame(bad_starts), "initial_failures")
    save(df, "endpoints")
    save(c, "curves")
    means = df.groupby(["case", "method"]).mean(numeric_only=True).reset_index()
    save(means, "means")
    effects = paired(df)
    save(effects, "effects")
    match = compare(df)
    save(match, "frontier")
    audit = audit_report()
    save(audit, "audit_effects")
    t = effects.set_index(["case", "metric", "ref"])
    x = match.query("kind=='weights' and floor==.965 and policy!='candidate'")
    assert len(x) == 7 and x.supported.all()
    u = df.query("case=='scarce' and method=='CheckCPA'")
    bad = int(u.failed.sum())
    cp = risk(bad, len(u))
    reps = audit.query("ref=='H1' and metric=='obj' and fit in ['12','64','256']")
    assert len(reps) == 3
    criteria = dict(
        practical=t.loc[("scarce", "obj", "H1"), "delta"] >= 0.1,
        simultaneous=all(
            t.loc[("scarce", "obj", m), "lo99"] > 0
            for m in ("H1", "CheckH1", "CheckShuffle", "Shuffle", "SV")
        ),
        arm=t.loc[("scarce", "arm", "H1"), "lower"] > -0.05,
        geometry=t.loc[("scarce", "geometry", "H1"), "lower"] > -0.05,
        joint3=t.loc[("scarce", "joint", "H1"), "delta"] >= 0,
        wider=all(
            t.loc[(case, "joint", "H1"), "delta"] >= -0.05 for case in ("joint", "easy")
        ),
        prediction=t.loc[("scarce", "pred5", "H1"), "delta"] > 0,
        replication=all(reps.delta > 0),
        matched_arm=all(abs(x.arm_d) <= 0.01),
        matched_object=all(x.obj_l > 0),
        reliability=cp < 0.05,
        complete=df.stalled.fillna(0).sum() == 0 and not bad_starts,
    )
    result = dict(
        n=len(u),
        failures=bad,
        upper95=cp,
        criteria={k: bool(v) for k, v in criteria.items()},
        proceed=all(criteria.values()),
        records=len(df),
        points=len(c),
    )
    (E / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    print(
        means.query("case=='scarce'")[
            [
                "method",
                "arm",
                "obj",
                "joint",
                "pred5",
                "geometry",
                "held",
                "failed",
                "seconds",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
