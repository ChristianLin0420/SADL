"""Paired reanalysis from immutable tables only. Run from the SADL root."""

import hashlib, json
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path("docs/mh_peira")
S, P, C, O = [
    ROOT / n for n in ("final_gate_evidence", "gate2a4", "cube", "cross_study")
]
O.mkdir(exist_ok=True)
B = 10000
RNG = 171226
inputs = {}


def raw(p):
    data = p.read_bytes()
    inputs[str(p)] = hashlib.sha256(data).hexdigest()
    return data


def read(p):
    return json.loads(raw(p))


def table(p):
    raw(p)
    return pd.read_csv(p, float_precision="round_trip")


def check(p, h):
    raw(p)
    assert inputs[str(p)] == h, p


def canonical(d):
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def save(n, t):
    t = pd.DataFrame(t)
    t.to_csv(O / (n + ".csv"), index=False, float_format="%.12g")
    return t


def dump(n, d):
    (O / (n + ".json")).write_text(
        json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def pairs(t, arms, seeds):
    assert not t.duplicated(["seed", "arm"]).any()
    assert set(zip(t.seed, t.arm)) == {(s, a) for s in seeds for a in arms}


def synthetic():
    b = read(S / "BANK_FROZEN.json")
    h = b.pop("bank_sha256")
    assert (
        canonical(b)
        == h
        == read(S / "audit.json")["bank_sha256"]
        == read(S / "FINAL_GATE_COMPLETE.json")["bank_sha256"]
    )
    cfg = read(S / "frozen_protocol.json")
    assert canonical(cfg) == b["protocol_sha256"]
    source = hashlib.sha256()
    for folder in ["src/mh_peira_svreg", "experiments/linear_dynamics"]:
        for file in sorted(Path(folder).glob("*.py")):
            source.update(str(file).encode())
            source.update(raw(file))
    assert source.hexdigest() == cfg["source_digest"]
    assert (
        b["expected_seeds"] == [r["seed"] for r in b["entries"]] == list(range(40, 440))
    )
    selected = []
    for r in b["entries"]:
        ok = r["initial_validation"]["object_r2"] >= 0.7 and all(
            z["object_r2"] < 0.7 <= z["arm_r2"] for z in r["final_validations"]
        )
        assert ok == r["eligible"]
        if ok:
            selected.append(r["seed"])
    assert selected == b["eligible_seeds"] and len(selected) == 68
    labels = dict(svreg="A", h1_svreg="H", mh_svreg="M")
    data = table(S / "per_seed.csv").set_index(["seed", "method"])
    tr = []
    end = []
    spec = []
    for r in read(S / "per_seed.json"):
        s, a = r["seed"], labels[r["method"]]
        rec = data.loc[(s, r["method"])]
        v = r["validation_curve"]
        assert [u["step"] for u in v] == list(range(0, 2001, 100))
        hit = [
            u["step"]
            for i, u in enumerate(v)
            if i
            and all(min(q["object_r2"], q["arm_r2"]) >= 0.7 for q in v[i - 1 : i + 1])
        ]
        assert next(iter(hit), None) == r["recovery_step"]
        tr.extend(dict(seed=s, arm=a, **u) for u in v)
        donor = r["donor_test"]
        z = r["test"]
        row = dict(
            seed=s,
            arm=a,
            donor_object=donor["object_r2"],
            donor_arm=donor["arm_r2"],
            confirmed=int(donor["object_r2"] < 0.7 <= donor["arm_r2"]),
            joint=int(min(z["object_r2"], z["arm_r2"]) >= 0.7),
            recovered=int(bool(hit)),
        )
        for k in [
            "object_r2",
            "arm_r2",
            "effective_rank",
            "arm_distance_rho",
            "jaggedness",
        ]:
            np.testing.assert_allclose(rec[k], z[k])
            row[k] = z[k]
        for j in [1, 2, 4, 8]:
            for x, m in [(z, a)] + ([(donor, "D")] if a == "A" else []):
                eig = x[f"spectrum_h{j}"]
                assert len(eig) == 4 and np.all(np.diff(eig) >= 0)
                spec.append(
                    dict(
                        seed=s,
                        arm=m,
                        h=j,
                        alignment=x[f"align_h{j}"],
                        commutator=x[f"commutator_h{j}"],
                        **{f"eig{i+1}": e for i, e in enumerate(eig)},
                    )
                )
            row[f"align{j}"] = z[f"align_h{j}"]
            row[f"lambda_min{j}"] = z[f"spectrum_h{j}"][0]
        end.append(row)
    t = save("synthetic", end)
    pairs(t, "AHM", selected)
    assert (t.groupby("seed")[["donor_object", "donor_arm"]].nunique() == 1).all().all()
    assert t.confirmed.sum() == 62 * 3
    sp = save("lagged_spectra", spec)
    save(
        "lag_summary",
        sp.groupby(["arm", "h"])
        .mean(numeric_only=True)
        .drop(columns="seed")
        .reset_index(),
    )
    return t, save("synthetic_curves", tr)


def visual(d):
    cube = d == C
    cfg = read(d / "freeze.json")
    finals = read(d / "finals.json")
    t = table(d / "endpoints.csv")
    c = table(d / "curves.csv")
    p = table(d / "planner.csv")
    pairs(t, cfg["arms"], cfg["seeds"])
    assert set(finals) == {f"{s}_{a}" for s, a in zip(t.seed, t.arm)}
    if cube:
        for file, h in cfg["files"].items():
            if file.startswith("runs/"):
                file = C / Path(file).name
                if not file.exists():
                    continue
            check(Path(file), h)
        pair = read(C / "pairing.json")
        train = table(C / "training.csv")
        assert train.steps.sum() == 212604
        for k, v in finals.items():
            assert pair[k]["initial"] == pair[k[:4] + "_A"]["initial"]
            if k[-1] == "L":
                assert pair[k]["fork"]["step"] == 2531
            assert sorted(map(int, v["snap"])) == [
                x for x in cfg["pct"] if k[-1] != "L" or x > 50
            ]
        t = t.merge(
            train[["seed", "arm", "clipped", "over_1000", "norm_peak", "grad_median"]],
            on=["seed", "arm"],
            validate="1:1",
        )
        assert len(c) == 2208
        c = c[c.split == "test"].copy()
        for s, g in c[c.pct <= 50].groupby("seed"):
            u, w = [
                g[g.arm == j]
                .drop(columns="arm")
                .sort_values("pct")
                .reset_index(drop=True)
                for j in "AL"
            ]
            pd.testing.assert_frame_equal(u, w)
        for (s, a), g in c[c.pct <= 50].groupby(["seed", "arm"]):
            g = g.sort_values("pct")
            for k, f in [
                ("Z_height", "Z_early"),
                ("Z_residual", "Z_residual_early"),
                ("Z_beyond_arm", "Z_beyond_arm_early"),
            ]:
                np.testing.assert_allclose(
                    t.loc[(t.seed == s) & (t.arm == a), f],
                    np.trapezoid(g[k], x=g.pct) / 50,
                )
        for site in "ZH":
            rd = table(C / "ridges.csv")
            for r, tag in [(0.001, "weak"), (1.0, "main"), (100.0, "strong")]:
                q = rd[(rd.site == site) & (rd.ridge == r)].rename(
                    columns={"arm": "gripper", "treatment": "arm"}
                )
                col = site + "_" + tag
                t = t.merge(
                    q[["seed", "arm", "height"]].rename(columns={"height": col}),
                    on=["seed", "arm"],
                    validate="1:1",
                )
                if tag == "main":
                    np.testing.assert_allclose(t[col], t[site + "_height"])
        grid = cfg["pct"]
    else:
        ev = read(P / "eval_freeze.json")
        for k, h in {**cfg["sources"], **ev["source"]}.items():
            check(Path(k), h)
        for name, h in [
            ("development", cfg["dev"]),
            ("partition", cfg["partition"]),
            ("ridges", cfg["ridges"]),
            ("freeze", ev["train"]),
            ("finals", ev["inputs"]),
        ]:
            check(P / (name + ".json"), h)
        train = read(P / "training.json")
        for k, v in finals.items():
            for f in ("first", "initial", "order"):
                assert v[f] == finals[k[:4] + "_A"][f]
            assert train[k]["checkpoint"] == v["sha"]
        t["clipped"] = [train[f"{s}_{a}"]["clipping"] for s, a in zip(t.seed, t.arm)]
        grid = list(range(0, 101, 5))
    assert len(c) == len(t) * len(grid) and all(
        sorted(g.pct) == grid for _, g in c.groupby(["seed", "arm"])
    )
    for x in [t, c]:
        x["neg_energy"] = -x.energy
        for name in [
            k for k in x if k.endswith("_error") and k.startswith(("Z_", "H_"))
        ]:
            x["gain_" + name] = -x[name]
    assert not p.duplicated(["seed", "arm", "episode", "start"]).any()
    assert (
        len(p) == len(t) * 50 and len(p[["episode", "start"]].drop_duplicates()) == 50
    )
    p["success"] = p.success.astype(int)
    if cube:
        assert (p.moved == (p.initial_cm > 4)).all() and (p.lift == (p.dz_cm > 4)).all()
    maps = {"all": p}
    if cube:
        maps.update(movement=p[p.moved], lift=p[p.lift])
    mats = {}
    for n, q in maps.items():
        v = q.pivot(
            index=["seed", "arm"], columns=["episode", "start"], values="success"
        )
        assert not v.isna().any().any()
        mats[n] = v
        name = "cem_" + n
        t = t.merge(
            v.mean(axis=1).rename(name).reset_index(),
            on=["seed", "arm"],
            validate="1:1",
        )
    if not cube:
        np.testing.assert_allclose(t.cem_all, t.success)
    return t, c, mats


@lru_cache(None)
def draws(n):
    return np.random.default_rng(RNG).integers(n, size=(B, n))


def ci(v):
    v = v[np.isfinite(v)]
    return np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)


def corr(x, y):
    a = x - x.mean(-1, keepdims=True)
    b = y - y.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    ok = (np.ptp(x, axis=-1) > 0) & (np.ptp(y, axis=-1) > 0)
    return (a * b).sum(-1) / np.where(ok, den, np.nan)


def coef(x, y):
    return np.stack(
        [corr(x, y), corr(rankdata(x, axis=-1), rankdata(y, axis=-1))], axis=-1
    )


def estimates(x, y, boot=True):
    x, y = map(lambda z: np.asarray(z, float), (x, y))
    use = np.isfinite(x) & np.isfinite(y)
    x, y = x[use], y[use]
    n = len(x)
    r = dict(n=n, x_unique=len(np.unique(x)), y_unique=len(np.unique(y)))
    if n < 3:
        return r
    c = coef(x, y)
    if boot:
        ii = draws(n)
        v = coef(x[ii], y[ii])
    for k, m in enumerate(["pearson", "spearman"]):
        r[m] = c[k]
        if boot:
            r[m + "_lo"], r[m + "_hi"] = ci(v[:, k])
            r[m + "_valid"] = int(np.isfinite(v[:, k]).sum())
    return r


def diffsets(t, contrasts):
    z = {
        a: u.set_index("seed").sort_index().select_dtypes("number")
        for a, u in t.groupby("arm")
    }
    for j in contrasts:
        a, b = j
        assert z[a].index.equals(z[b].index)
        z[j] = z[a] - z[b]
    return z


def effects(t, contrasts, study):
    rows = []
    per = []
    z = diffsets(t, contrasts)
    for ab in contrasts:
        for m, v in z[ab].items():
            if not np.isfinite(v).all():
                continue
            x = v.to_numpy()
            n = len(x)
            loo = (x.sum() - x) / (n - 1)
            lo, hi = ci(x[draws(n)].mean(1))
            rows.append(
                dict(
                    study=study,
                    key=ab,
                    metric=m,
                    n=n,
                    mean=x.mean(),
                    median=np.median(x),
                    positive=sum(x > 0),
                    lo=lo,
                    hi=hi,
                    loo_low=loo.min(),
                    loo_high=loo.max(),
                )
            )
            per.extend(
                dict(study=study, key=ab, metric=m, seed=s, delta=u, leave_out=w)
                for s, u, w in zip(v.index, x, loo)
            )
    return rows, per


def trajectories(study, c, metrics, targets):
    rows = []
    for (s, a), g in c.groupby(["seed", "arm"]):
        g = g.sort_values("pct" if "pct" in g else "step")
        portions = {"entire": g}
        if study == "Cube":
            portions["suffix"] = g[g.pct >= 50]
        for seg, h in portions.items():
            for x in metrics:
                for y in targets:
                    for transform in ["levels", "changes"]:
                        u, v = h[x].to_numpy(), h[y].to_numpy()
                        if transform == "changes":
                            u, v = np.diff(u), np.diff(v)
                        rows.append(
                            dict(
                                study=study,
                                seed=s,
                                arm=a,
                                part=seg,
                                transform=transform,
                                signal=x,
                                target=y,
                                **estimates(u, v, False),
                            )
                        )
    return rows


def summarize(t):
    rows = []
    keys = ["study", "arm", "part", "transform", "signal", "target"]
    for idx, g in t.groupby(keys):
        r = dict(zip(keys, idx))
        for name in ["pearson", "spearman"]:
            x = g[name].dropna().to_numpy()
            r[name + "_valid"] = len(x)
            if len(x):
                r[name] = np.median(x)
                r[name + "_lo"], r[name + "_hi"] = ci(
                    np.median(x[draws(len(x))], axis=1)
                )
        rows.append(r)
    return rows


def planning(study, mats, t, contrasts, signals):
    rows = []
    z = diffsets(t, contrasts)
    for part, v in mats.items():
        blocks = {
            a: v.xs(a, level="arm").sort_index().to_numpy() for a in t.arm.unique()
        }
        for key in contrasts:
            blocks[key] = blocks[key[0]] - blocks[key[1]]
        for k, g in blocks.items():
            n, m = g.shape
            seed = draws(n)
            task = np.random.default_rng(RNG + 1).integers(m, size=(B, m))
            y = g.mean(1)
            np.testing.assert_allclose(y, z[k]["cem_" + part], atol=1e-12)
            # Keep integer hit counts for tied paired differences.
            ys = g[seed[:, :, None], task[:, None, :]].mean(2)
            r = dict(
                study=study,
                group=part,
                key=k,
                n_tasks=m,
                n_seeds=n,
                success=y.mean(),
                hits=g.sum(),
            )
            for name, series in [
                ("seed", y[seed].mean(1)),
                ("task", g.mean(0)[task].mean(1)),
                ("crossed", ys.mean(1)),
            ]:
                r[name + "_lo"], r[name + "_hi"] = ci(series)
            for x in signals:
                u = z[k][x].to_numpy()
                vals = coef(u[seed], ys)
                for j, metric in enumerate(["pearson", "spearman"]):
                    name = x + "_" + metric
                    r[name] = coef(u, y)[j]
                    r[name + "_lo"], r[name + "_hi"] = ci(vals[:, j])
                    r[name + "_valid"] = np.isfinite(vals[:, j]).sum()
            rows.append(r)
    return rows


def events(d, c):
    ev = table(d / "events.csv")
    for (s, a), g in c.groupby(["seed", "arm"]):
        q = ev[(ev.seed == s) & (ev.arm == a)]
        g = g.sort_values("pct")
        targets = (
            [("Z_height", "Z_arm"), ("H_height", "H_arm")]
            if d == C
            else [("agent", "block"), ("block", "agent")]
        )
        for name, other in targets:
            row = (
                q[(q.site == name[0]) & (q.split == g.split.iloc[0])]
                if d == C
                else q[q.factor == name]
            ).iloc[0]
            u, w = g[name].to_numpy() >= 0.7, g[other].to_numpy() >= 0.7
            first = lost = back = None
            for i, p in enumerate(g.pct):
                if i == 0:
                    continue
                h = u[i - 1 : i + 1]
                arm = w[i - 1 : i + 1].all()
                if first is None and h.all():
                    first = p
                if first is not None and not h.any() and arm and lost is None:
                    lost = p
                if lost is not None and h.all() and arm and back is None:
                    back = p
            for x, y in zip(
                [first, lost, back], [row.acquired, row.lost, row.recovered]
            ):
                assert x == y or (x is None and pd.isna(y)), (s, a, name, x, y)
            if d == C:
                assert (u[-2:].all() and w[-2:].all()) == row.retained


def main():
    syn, sc = synthetic()
    pt, pc, pm = visual(P)
    cu, cc, cm = visual(C)
    events(P, pc)
    events(C, cc)
    events(C, table(C / "curves.csv").query("split=='val'"))
    print("verified samples", len(syn), len(pt), len(cu), flush=True)
    allcorr = []
    time = []
    effects_all = []
    detail = []
    plans = []
    for study, t, c, mats, contrasts, signals, targets, stream, readouts in [
        (
            "Synthetic",
            syn,
            sc,
            {},
            ["HA", "MA", "MH"],
            ["effective_rank", "align1", "align2", "align4", "align8", "lambda_min1"],
            ["object_r2", "arm_r2", "arm_distance_rho"],
            ["effective_rank"],
            ["object_r2", "arm_r2"],
        ),
        (
            "PushT",
            pt,
            pc,
            pm,
            ["EA", "ML", "MA", "LA"],
            ["neg_energy", "Z_rank", "excitation", "transmission"],
            [
                "Z_agent",
                "Z_block",
                "gain_Z_agent_error",
                "gain_Z_block_error",
                "Z_rho_full",
                "cem_all",
            ],
            ["neg_energy", "rank"],
            ["agent", "block"],
        ),
        (
            "Cube",
            cu,
            cc,
            cm,
            ["EA", "LA", "SA", "EL"],
            ["neg_energy", "Z_rank", "excitation", "transmission"],
            [
                "Z_height",
                "Z_residual",
                "Z_beyond_arm",
                "Z_arm",
                "Z_free",
                "gain_Z_arm_error",
                "gain_Z_cube_error",
                "Z_rho",
                "cem_all",
                "cem_movement",
                "cem_lift",
            ],
            ["neg_energy", "Z_rank", "excitation", "transmission"],
            ["Z_height", "Z_arm", "Z_free", "Z_residual", "Z_beyond_arm"],
        ),
    ]:
        t = t.copy()
        if study == "Cube":
            for m in mats:
                t["cem_" + m] = np.rint(t["cem_" + m] * mats[m].shape[1])
        elif study == "PushT":
            t["cem_all"] = np.rint(t.cem_all * 50)
        time.extend(trajectories(study, c, stream, readouts))
        for k, g in diffsets(t, contrasts).items():
            for x in signals:
                for y in targets:
                    allcorr.append(
                        dict(
                            study=study,
                            key=k,
                            signal=x,
                            target=y,
                            **estimates(g[x], g[y]),
                        )
                    )
        if mats:
            for m in mats:
                t["cem_" + m] /= mats[m].shape[1]
            plans.extend(planning(study, mats, t, contrasts, signals))
        eff, per = effects(t, contrasts, study)
        effects_all.extend(eff)
        detail.extend(per)
        print("Analyzed", study, flush=True)
    save("correlations", allcorr)
    save("trajectory_summary", summarize(save("trajectory", time)))
    save("planning", plans)
    save("effects", effects_all)
    save("paired", detail)
    save(
        "visual_endpoints",
        pd.concat([pt.assign(study="PushT"), cu.assign(study="Cube")]),
    )
    checks = []
    for key in ["EA", "LA", "SA"]:
        a, b = [cu[cu.arm == k].set_index("seed") for k in key]
        for label, keep in [
            ("all", a.index),
            ("no_extreme_in_pair", a.index[(a.over_1000 + b.over_1000) == 0]),
            ("omit_4301", a.index[a.index != 4301]),
        ]:
            for m in [
                "Z_early",
                "Z_height",
                "Z_residual",
                "Z_beyond_arm",
                "Z_free",
                "Z_cube_error",
                "Z_arm_error",
                "Z_rho",
            ]:
                z = a.loc[keep, m] - b.loc[keep, m]
                checks.append(
                    dict(
                        key=key,
                        metric=m,
                        sensitivity=label,
                        n=len(z),
                        estimate=z.mean(),
                        positive=sum(z > 0),
                        seeds=" ".join(map(str, keep)),
                    )
                )
    save("clipping_sensitivity", checks)
    dump("inputs", inputs)


if __name__ == "__main__":
    main()
