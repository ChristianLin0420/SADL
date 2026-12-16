"""Audit paired training, analyze sealed readouts and export review data."""

from pathlib import Path
import json, shutil
import numpy as np
import pandas as pd
from experiments.cube.rules import paired, decision, integral, classify
from experiments.cube.measure import ROOT, SEEDS, ARMS, PCTS, read, digest, rho, collect

OUT = Path("docs/mh_peira/cube")


def save(name, rows):
    t = pd.DataFrame(rows)
    t.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")
    return t


def dump(name, x):
    (OUT / (name + ".json")).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def archive(*names):
    for n in names:
        shutil.copyfile(ROOT / (n + ".json"), OUT / (n + ".json"))


def training():
    collect()
    out = []
    initials = {}
    for s in SEEDS:
        b = read(ROOT / f"{s}_A/logs.json")
        for a in ARMS:
            k = f"{s}_{a}"
            d = ROOT / k
            info = read(d / "complete.json")
            assert digest(d / "contract.json") == info["contract"]
            c = read(d / "contract.json")
            assert c["initial"] == read(ROOT / f"{s}_A/initial.json")
            assert c["initial"]["file"] == digest(ROOT / f"init_{s}.pt")
            initials[k] = dict(
                initial=c["initial"], fork=read(d / "fork.json") if a == "L" else None
            )
            logs = read(d / "logs.json")
            if a in "EL":
                for m in ["svreg", "pred"]:
                    assert logs[0][m] == b[logs[0]["step"] - 1][m]
            assert all(np.isfinite(list(r.values())).all() for r in logs)
            t = pd.DataFrame(logs)
            assert t.active.sum() == (2531 if a in "EL" else 0)
            assert np.array_equal(t.step, np.arange(2532 if a == "L" else 1, 5063))
            assert np.array_equal(t.lr, [b[i - 1]["lr"] for i in t.step])
            r = dict(
                seed=s,
                arm=a,
                seconds=info["seconds"],
                gpu=info["receipt"]["physical_gpu"],
                peak_MiB=info["peak"],
                steps=len(t),
                lr_sum=t.lr.sum(),
                active_lr=t.lr[t.active].sum(),
                clipped=(t.norm > 1).mean(),
                norm_peak=t.norm.max(),
                norm_step=t.step[t.norm.idxmax()],
                over_1000=(t.norm > 1000).sum(),
                norm_median=t.norm.median(),
            )
            for m in [
                "pred",
                "svreg",
                "loss",
                "norm",
                "slow",
                "gate",
                "energy",
                "jitter_h1",
            ]:
                if m in t:
                    r["mean_" + m] = t[m].mean()
                    r["last_" + m] = t[m].dropna().iloc[-1]
            if a in "EL":
                g = 0.003 * t.aux_grad / t.base_grad
                r.update(
                    grad_n=g.count(),
                    grad_median=g.median(),
                    grad_peak=g.max(),
                    jitter_steps=(t.jitter_h1 > 0).sum(),
                )
            out.append(r)
    t = save("training", out)
    assert t.steps.sum() == 212604
    dump("pairing", initials)


def comparisons(t):
    comp = []
    flags = []
    for arm, control in ["EA", "LA", "SA", "ES", "EL"]:
        x, y = [t[t.arm == a].set_index("seed").sort_index() for a in (arm, control)]
        assert list(x.index) == list(y.index) == list(SEEDS)
        for m in x.select_dtypes("number"):
            z = x[m] - y[m]
            if not np.isfinite(z).all():
                continue
            comp.append(
                dict(
                    contrast=arm + control,
                    metric=m,
                    treated=x[m].mean(),
                    control=y[m].mean(),
                    **paired(z),
                )
            )
            if control == "A" and m in [
                p + "_" + f
                for p in "ZH"
                for f in [
                    "height",
                    "free",
                    "arm",
                    "free_x",
                    "free_y",
                    "xy",
                    "rbf_height",
                    "rbf_free",
                    "rbf_arm",
                ]
            ]:
                for s in z[z < -0.1].index:
                    flags.append(
                        dict(seed=s, contrast=arm + control, metric=m, delta=z[s])
                    )
        if control == "A":
            delta = {
                m: (x["Z_" + m] - y["Z_" + m]).to_numpy()
                for m in [
                    "early",
                    "arm",
                    "free",
                    "cube_error",
                    "incremental",
                    "contact",
                ]
            }
            if arm == "E":
                dump("decision", decision(delta))
    save("comparisons", comp)
    save(
        "declines", pd.DataFrame(flags, columns=["seed", "contrast", "metric", "delta"])
    )


def correlations(t, c):
    stats = []

    def append(x, kind, key, metrics):
        for m in metrics:
            for y in ["Z_height", "Z_arm", "Z_free", "Z_residual", "Z_contact"]:
                stats.append(
                    dict(
                        group=kind,
                        key=key,
                        measure=m,
                        target=y,
                        n=len(x),
                        x_unique=x[m].nunique(),
                        y_unique=x[y].nunique(),
                        rho=rho(x[m].to_numpy(), x[y].to_numpy()),
                    )
                )

    metrics = ["energy", "excitation", "transmission", "Z_rank", "H_rank"]
    for (s, a), d in c[c.split == "test"].groupby(["seed", "arm"]):
        append(d, "trajectory", f"{s}_{a}", metrics)
    for a in ARMS:
        x = t[t.arm == a].set_index("seed").sort_index().select_dtypes("number")
        append(x, "endpoint", a, metrics + ["Z_initial"])
        if a != "A":
            append(
                x
                - t[t.arm == "A"]
                .set_index("seed")
                .sort_index()
                .select_dtypes("number"),
                "difference",
                a + "A",
                metrics,
            )
    save("correlations", stats)


def main():
    training()
    archive("data", "development", "scenes", "split", "freeze", "finals", "cohorts")
    cohorts = read(ROOT / "cohorts.json")
    events = []
    end = []
    curves = []
    ridges = []
    routes = []
    spectra = []
    pr = []
    pca = {}
    for s in SEEDS:
        for a in ARMS:
            k = f"{s}_{a}"
            key = dict(seed=s, arm=a)
            d = ROOT / k
            for split in ["val", "test"]:
                curve = read(d / (split + ".json"))
                assert sorted(map(int, curve)) == PCTS
                if a == "L":
                    parent = read(ROOT / f"{s}_A" / (split + ".json"))
                    assert all(curve[str(p)] == parent[str(p)] for p in PCTS if p <= 50)
                scores = [curve[str(p)]["scores"] for p in PCTS]
                curves.extend(
                    dict(**key, split=split, pct=p, **v) for p, v in zip(PCTS, scores)
                )
                for site in "ZH":
                    cl = classify(
                        *[
                            [v[site + "_" + m] for v in scores]
                            for m in ["height", "arm"]
                        ]
                    )
                    if split == "val" and site == "Z":
                        assert cl == cohorts[k]
                    events.append(
                        dict(
                            **key,
                            site=site,
                            split=split,
                            baseline_mid=cohorts[f"{s}_A"]["mid"],
                            **cl,
                        )
                    )
            row = dict(**key, **scores[-1])
            for site in "ZH":
                for m in ["height", "arm", "free", "residual", "beyond_arm", "contact"]:
                    if site + "_" + m not in scores[0]:
                        continue
                    name = site + "_" + ("" if m == "height" else m + "_")
                    v = [t[site + "_" + m] for t in scores]
                    row.update(
                        {
                            name + "initial": v[0],
                            name + "early": integral(v),
                            name + "mid": v[PCTS.index(50)],
                        }
                    )
                z = np.load(d / (site + "_pca.npz"))
                ev = z["values"]
                spectra.extend(
                    dict(**key, site=site, component=i + 1, value=x, share=x / ev.sum())
                    for i, x in enumerate(ev)
                )
                if s == 4300:
                    pca[a + site] = z["coord"]
                    for j in ["y", "contact", "idx"]:
                        if j in pca:
                            assert np.array_equal(pca[j], z[j])
                        else:
                            pca[j] = z[j]
            end.append(row)
            ridges.extend(
                dict(seed=s, treatment=a, **r) for r in curve["100"]["ridges"]
            )
            extra = read(d / "supplement.json")
            pr.extend(dict(**key, **r) for r in extra["pr"])
            for r, u in zip(
                curve["100"]["routes"],
                sorted(
                    extra["routes"],
                    key=lambda v: (
                        "ZH".index(v["site"]),
                        v["factor"] == "arm",
                        v["scene"],
                    ),
                ),
                strict=True,
            ):
                assert all(r[m] == u[m] for m in ["scene", "factor", "site"])
                routes.append(dict(**key, **r, jag=u["jag"]))
    np.savez_compressed(OUT / "pca.npz", **pca)
    np.savez_compressed(
        OUT / "renders.npz",
        **{
            k: np.load(ROOT / (k + "_routes.npz"))["images"][0, ::10]
            for k in ["cube", "arm"]
        },
    )
    save("spectra", spectra)
    save("pr", pr)
    save("routes", routes)
    save("ridges", ridges)
    c = save("curves", curves)
    assert len(c) == 2208 and len(routes) == 4608
    save("events", events)
    t = save("endpoints", end)
    comparisons(t)
    correlations(t, c)
    print("Verified training, cohorts, readouts and controls", len(t))


if __name__ == "__main__":
    main()
