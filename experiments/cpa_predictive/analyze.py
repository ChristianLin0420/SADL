"""Rebuild the preregistered decision, grouped estimates and diagnostic tables."""

from .verify import O
import pandas as pd
import numpy as np
import json

S = range(7540, 7544)
keys = ["101", "100", "A", "H"]


def read(name):
    return json.loads((O / name).read_text())


def table(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(O / (name + ".csv"), index=False, float_format="%.10g")
    return df


def ci(x, q=0.025):
    rng = np.random.default_rng(80407)
    x = np.asarray(x)
    if x.ndim == 1:
        est = rng.choice(x, (10000, len(x))).mean(-1)
    else:
        est = []
        for _ in range(100):
            a = rng.integers(len(x), size=(100, len(x)))
            b = rng.integers(x.shape[1], size=(100, x.shape[1]))
            est.extend(x[a[:, :, None], b[:, None, :]].mean((1, 2)))
    return [x.mean(), *np.quantile(est, [q, 1 - q])]


def evaluate():
    rows = []
    checks = []
    report = []
    fold = []
    for s in S:
        for name, v in read(f"fold_{s}.json").items():
            fold.append(dict(seed=s, arm=name, **v))
        for k in keys:
            ext = np.load(O / f"check_{s}_{k}.npz")
            for mode in ["main", "old8", "gray", "empty", "rich"]:
                p = np.load(O / f"risk_{s}_{k}_{mode}.npz")
                cfg = read(f"{s}_{k}_{mode}.json")
                v = p["risk"]
                assert np.isfinite(v).all() and v.shape[-1] == 512
                for j, name in enumerate(p["names"]):
                    gains = v[:, 0] - v[:, j]
                    rows.append(
                        dict(
                            seed=s,
                            phase=k,
                            mode=mode,
                            method=name,
                            state=gains[0].mean(),
                            interaction=gains[1].mean(),
                            state_risk=v[0, j].mean(),
                            response_risk=v[1, j].mean(),
                        )
                    )
                pred = cfg["chosen"]
                if mode != "main":
                    continue
                assert list(p["names"][:3]) == ["original", "joint", "shuffle"]
                state = (v[0, 0] - v[0, 1]).mean()
                response = (v[1, 0] - v[1, 1]).mean()
                inc, lower, upper = ci(v[1, 2] - v[1, 1], 0.05 / 4)
                ok = (
                    (pred["lo"] >= 0)
                    and state >= -0.01
                    and response >= 0.02
                    and lower > 0
                )
                checks.append(
                    dict(
                        seed=s,
                        phase=k,
                        donor=cfg["donor"],
                        pred_margin=pred["lo"],
                        p=pred["p"],
                        pred_state=pred["state"],
                        pred_interaction=pred["interaction"],
                        actual_state=state,
                        actual_interaction=response,
                        over_shuffle=inc,
                        lower=lower,
                        upper=upper,
                        passes=ok,
                        unprotected_state=ext["unprotected"][0].mean(),
                        unprotected_interaction=ext["unprotected"][1].mean(),
                        fresh_cross=ext["fresh1"].item(),
                        new_energy=ext["fresh_energy"][1],
                        pre_state=(v[0, 0] - ext["pre0"]).mean(),
                        pre_interaction=(v[1, 0] - ext["pre1"]).mean(),
                    )
                )
                for name, ary in [
                    ("state", v[0, 0] - v[0, 1]),
                    ("interaction", v[1, 0] - v[1, 1]),
                    ("joint_vs_shuffle", v[1, 2] - v[1, 1]),
                ]:
                    report.append(
                        dict(
                            seed=s,
                            phase=k,
                            metric=name,
                            estimate=ary.mean(),
                            lo=ci(ary)[1],
                            hi=ci(ary)[2],
                        )
                    )
    table(rows, "risk")
    f = table(fold, "fold")
    print("fold maxima", f.max(numeric_only=True).to_dict())
    c = table(checks, "feasibility")
    table(report, "intervals")
    main = c[c.phase == "101"]
    print(main.round(6).to_string(index=False))
    count = int(main.passes.sum())
    (O / "decision.json").write_text(
        json.dumps(
            dict(required=3, passed=count, visual_authorized=count >= 3, cube=False),
            indent=2,
        )
        + "\n"
    )
    d = table(sum([read(f"decompose_{s}.json") for s in S], []), "decomposition")
    print(
        d.query('k=="101" and target=="interaction"')
        .groupby("method")
        .mean(numeric_only=True)
        .round(6)
        .to_string()
    )


def decisions():
    truth = {
        tag: dict(np.load(O.parent / "compatibility" / f"{tag}_truth.npz"))
        for tag in ["natural", "paired", "conflict"]
    }
    methods = [
        "original",
        "joint",
        "shuffle",
        "state",
        "interaction",
        "random",
        "pca",
        "pooled",
    ]
    rows = []
    out = {}
    count = 0
    for s in S:
        for k in keys:
            meta = read(f"decision_{s}_{k}_original.json")
            count += 1
            assert max(meta["check"].values()) <= 1e-6
        for m in methods:
            app = np.load(O / f"decision_{s}_101_{m}.npz")
            q = np.load(O / f"compiled_{s}_{m}_scores.npz") if m != "original" else None
            for tag, d in truth.items():
                y = d["y"][..., -1].astype(bool)
                if y.ndim == 2:
                    y = y[:, None]
                for h in ["actual", "refit", "acquired", "incumbent", "reverse"]:
                    v = (
                        q[tag]
                        if h == "actual" and q is not None
                        else app[tag + "_" + ("refit" if h == "actual" else h)]
                    ).reshape(y.shape)
                    index = v.argmax(-1)
                    won = np.take_along_axis(y, index[..., None], axis=2)[..., 0]
                    both = won.all(1)
                    reach = y.any(-1)
                    robust = (
                        np.where(y, v, -np.inf).max(2) - np.where(~y, v, -np.inf).max(2)
                        > 0.02
                    ).all(1)
                    row = dict(
                        seed=s,
                        method=m,
                        head=h,
                        panel=tag,
                        n=len(y),
                        wins=won.sum(),
                        success=won.mean(),
                        joint=both.mean(),
                        joint_count=both.sum(),
                        robust=robust.mean(),
                        coverage=reach.mean(),
                        regret=reach.mean() - won.mean(),
                        brier=np.mean((y - v) ** 2),
                        top_bias=np.mean(v.max(2) - won),
                        rotation=np.mean(app["rotation"]),
                        pusher=np.mean(app["agent"]),
                        block=np.mean(app["block"]),
                    )
                    if tag == "natural":
                        sm = (
                            np.linalg.norm(
                                d["goal"][:, 2:4] - d["initial"][:, 2:4], axis=1
                            )
                            < 20
                        )
                        row.update(small=both[sm].mean(), large=both[~sm].mean())
                    if h == "actual":
                        out[s, m, tag] = dict(
                            idx=index,
                            pose=won.mean(1),
                            joint=both.astype(float),
                            robust=robust.astype(float),
                        )
                        ref = out[s, "original", tag]
                        row.update(
                            better=(both > ref["joint"]).sum(),
                            worse=(both < ref["joint"]).sum(),
                            different=(index != ref["idx"]).any(1).sum(),
                        )
                    rows.append(row)
    assert count == 16
    a = table(rows, "downstream")
    agg = (
        a.query('head=="actual"')
        .groupby(["method", "panel"])
        .mean(numeric_only=True)
        .reset_index()
    )
    table(agg, "decision_means")
    print(
        agg[agg.method.isin(["joint", "original", "shuffle", "interaction"])][
            [
                "method",
                "panel",
                "success",
                "joint",
                "robust",
                "small",
                "large",
                "rotation",
                "pusher",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    rows = []
    for tag in truth:
        for metric in ["pose", "joint", "robust"]:
            for base in ["original", "shuffle", "state"]:
                x = np.stack(
                    [
                        out[s, "joint", tag][metric] - out[s, base, tag][metric]
                        for s in S
                    ]
                )
                m, l, h = ci(x)
                rows.append(
                    dict(
                        panel=tag,
                        metric=metric,
                        base=base,
                        estimate=m,
                        low=l,
                        high=h,
                        **{str(s): v for s, v in zip(S, x.mean(1))},
                    )
                )
    d = table(rows, "decision_contrasts")
    print(d[d.base == "original"].round(5).to_string(index=False))


def paths():
    rows = []
    for s in S:
        for k, m in [
            ("A", "original"),
            ("100", "original"),
            ("101", "original"),
            ("H", "original"),
            ("101", "joint"),
            ("101", "shuffle"),
            ("101", "state"),
        ]:
            d = np.load(O / f"decision_{s}_{k}_{m}.npz")
            for i in range(24):
                rows.append(
                    dict(
                        seed=s,
                        phase=k,
                        method=m,
                        sweep=i,
                        **{q: d[q][i] for q in ("block", "agent", "rotation")},
                    )
                )
    table(rows, "paths")


def synth():
    df = pd.concat([pd.read_csv(O / f"synthetic{s}.csv") for s in S])
    assert (
        len(df) == 4320 and np.isfinite(df.select_dtypes(include="number")).all().all()
    )
    ix = ["world", "seed", "k", "case"]
    assert not df.duplicated(ix + ["method"]).any()
    m = df.set_index(ix + ["method"])
    # Counterfactual application with abstention uses only the predicted margin.
    z = m.xs("joint", level="method").copy()
    b = m.xs("H1", level="method")
    z.loc[z.margin < 0] = b.loc[z.margin < 0]
    z["method"] = "joint_policy"
    df = pd.concat([df, z.reset_index()])
    df["feasible"] = df.margin >= 0
    table(
        df.groupby(["world", "k", "case", "method"])
        .mean(numeric_only=True)
        .reset_index(),
        "synthetic_all",
    )
    metrics = ["object", "arm", "response", "state", "regret"]
    rows = []
    for (world, case), d in df.groupby(["world", "case"]):
        for method, a in d.groupby("method"):
            u = a.groupby("seed")[metrics].mean()
            b = d[d.method == "H1"].groupby("seed")[metrics].mean()
            for key in metrics:
                estimate, l, h = ci(u[key] - b[key])
                rows.append(
                    dict(
                        world=world,
                        case=case,
                        method=method,
                        metric=key,
                        value=u[key].mean(),
                        delta=estimate,
                        lo=l,
                        hi=h,
                    )
                )
    table(rows, "synthetic_paired")


if __name__ == "__main__":
    evaluate()
    synth()
    paths()
    decisions()
