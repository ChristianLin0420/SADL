"""Paired endpoint analysis. All statistics are computed on seed-level values."""

import json, shutil, gzip
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.cube.rules import paired
from experiments.pusht.design import read, digest
from .match import ROOT, OLD, K, SEEDS

OUT = Path("docs/mh_peira/correspondence")
CUBE = OUT.parent / "cube"
METHODS = "ALCESO"


def save(name, rows):
    d = pd.DataFrame(rows)
    d.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")
    return d


def dump(name, values):
    (OUT / (name + ".json")).write_text(
        json.dumps(values, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


def main():
    for stem in ["design", "smoke", "support", "finals"]:
        shutil.copyfile(ROOT / (stem + ".json"), OUT / (stem + ".json"))
    for k, h in read(ROOT / "design.json")["files"].items():
        assert digest(k) == h
    support = read(ROOT / "support.json")
    motion = []
    for s, d in support["seeds"].items():
        for a, v in zip("LC", d["moments"]):
            r = dict(
                seed=s,
                arm=a,
                used=d["used"],
                total=d["total"],
                coverage=d["used"] / d["total"],
                minimum=d["minimum"],
            )
            for m, (x, x2) in zip(support["features"], v):
                r[m] = x / r["used"]
                r[m + "_sd"] = np.sqrt(x2 / r["used"] - r[m] ** 2)
            motion.append(r)
    save("motion", motion)
    old_routes = pd.read_csv(CUBE / "routes.csv")
    tbl = []
    trains = []
    routes = []
    ridges = []
    hashes = {}
    height_sd = read(OLD / "data.json")["support"]["test"]["height_sd"]
    with open(OUT / "logs.jsonl.gz", "wb") as buf, gzip.GzipFile(
        fileobj=buf, mode="wb", mtime=0
    ) as gz:
        for s in SEEDS:
            base = read(OLD / f"{s}_A/logs.json")[K:]
            for a in METHODS:
                new = a in "LC"
                k = f"{s}_{'L' if a=='O' else a}"
                path = (ROOT if new else OLD) / k
                j = read(path / "test.json")
                endpoints = j if new else j["100"]
                hashes[str(path / "test.json")] = digest(path / "test.json")
                info = read(path / "complete.json")
                assert digest(path / "logs.json") == info["logs"]
                logs = read(path / "logs.json")
                frame = pd.DataFrame(logs[-K:])
                assert len(frame) == K and np.array_equal(
                    frame.step, np.arange(K + 1, 2 * K + 1)
                )
                assert np.array_equal(frame.lr, [x["lr"] for x in base])
                assert all(np.isfinite(list(r.values())).all() for r in logs)
                if new:
                    assert info == read(ROOT / "finals.json")[k]
                    assert digest(path / "p100.pt") == info["weights"]
                    assert all(
                        logs[0][m] == base[0][m] for m in ["pred", "lr", "svreg"]
                    )
                    assert logs[0]["mh_peira_eta"] == 1
                    assert frame.pairs_h1.sum() == support["seeds"][str(s)]["used"]
                    gz.write(
                        (json.dumps({k: logs}, separators=(",", ":")) + "\n").encode()
                    )
                stat = dict(
                    seed=s,
                    arm=a,
                    seconds=info["seconds"],
                    peak_MiB=info["peak"],
                    recorded_steps=len(logs),
                    clip=(frame.norm > 1).mean(),
                    norm_max=frame.norm.max(),
                    pred=frame.pred.mean(),
                    loss=frame.loss.mean(),
                    svreg=frame.svreg.mean(),
                )
                if a in "LCO":
                    ratios = 0.003 * frame.aux_grad / frame.base_grad
                    stat.update(
                        grad_count=ratios.count(),
                        grad_ratio=ratios.median(),
                        peak_ratio=ratios.max(),
                        jitters=(frame.jitter_h1 > 0).sum(),
                        n_changed=(
                            (frame.pairs_h1 != frame.reported_pairs).sum() if new else 0
                        ),
                        initial_energy=frame.energy.iloc[0],
                    )
                trains.append(stat)
                z = endpoints["scores"]
                z["total_gain"] = z["Z_beyond_arm"] * (1 - z["Z_time_height"])
                z["rmse_mm"] = (
                    1000
                    * height_sd
                    * np.sqrt(
                        (1 - z["Z_time_height"])
                        * (1 - z["Z_time_arm"] - z["Z_beyond_arm"])
                    )
                )
                if new:
                    rt = pd.DataFrame(endpoints["routes"])
                else:
                    rt = old_routes[(old_routes.seed == s) & (old_routes.arm == k[-1])]
                assert len(rt) == 96
                for (site, f), group in rt.groupby(["site", "factor"]):
                    assert len(group) == 24
                    assert abs(z[f"{site}_{f}_error"] - group.error.mean()) < 1e-8
                    z[f"{site}_{f}_route_jag"] = group.jag.mean()
                routes.extend(rt.assign(seed=s, arm=a).to_dict("records"))
                ridges.extend(dict(**r, seed=s, method=a) for r in endpoints["ridges"])
                tbl.append(dict(seed=s, arm=a, **z))
    dump("inputs", hashes)
    save("routes", routes)
    save("ridges", ridges)
    d = save("endpoints", tbl)
    t = save("training", trains)
    effects = []
    pairs = []
    for k in ["LC", "LA", "CA", "LO", "LS", "LE", "EA", "SA"]:
        x, y = [d[d.arm == a].set_index("seed").drop(columns="arm") for a in k]
        delta = x.astype(float) - y.astype(float)
        pairs.extend(delta.reset_index().assign(contrast=k).to_dict("records"))
        for m, v in delta.items():
            if not np.isfinite(v).all():
                continue
            effects.append(
                dict(
                    contrast=k,
                    metric=m,
                    **paired(v),
                    **{"omit_" + str(s): v.drop(s).mean() for s in SEEDS},
                )
            )
    p = save("pairs", pairs)
    e = save("effects", effects)
    v = p[p.contrast == "LC"]
    l = p[p.contrast == "LA"]
    q = paired(v.Z_beyond_arm)
    rules = dict(
        interval=q["lower"] > 0,
        signs=q["positive"] >= 8,
        useful=l.Z_beyond_arm.mean() > 0,
        cube=v.Z_cube_error.mean() < 0,
        gripper=l.Z_arm.mean() >= -0.05,
        arm_motion=l.Z_arm_error.mean() <= 0.05,
    )
    dump("decision", dict(primary=q, checks=rules, passed=all(rules.values())))
    print(q, rules)
    print(
        d.groupby("arm")[
            [
                "Z_height",
                "Z_beyond_arm",
                "rmse_mm",
                "Z_cube_error",
                "Z_arm",
                "Z_arm_error",
                "Z_rho",
                "Z_rank",
            ]
        ]
        .mean()
        .round(5)
        .to_string()
    )
    print(
        t.groupby("arm")[
            ["clip", "seconds", "norm_max", "grad_ratio", "jitters", "n_changed"]
        ]
        .mean()
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    main()
