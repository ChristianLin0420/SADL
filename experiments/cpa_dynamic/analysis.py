"""Portable empirical replay. No GPU or simulator needed."""

import json, hashlib, csv
import numpy as np
from pathlib import Path
from .witness import verify

T = Path("docs/mh_peira/conditional/dynamic")
SEEDS = [7510, 7511]


def read(name):
    return json.loads((T / f"{name}.json").read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(k, rows):
    with (T / (k + ".csv")).open("w") as fid:
        w = csv.DictWriter(fid, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def boot(x):
    x = np.atleast_2d(x)
    g = np.random.default_rng(78131)
    a = g.integers(len(x), size=(10000, len(x)))
    b = g.integers(x.shape[1], size=(10000, x.shape[1]))
    samples = x[a[:, :, None], b[:, None, :]].mean((1, 2))
    return dict(
        mean=float(x.mean()),
        lo=float(np.quantile(samples, 0.025)),
        hi=float(np.quantile(samples, 0.975)),
    )


def auc(q, y):
    d = q[:, :, None] - q[:, None, :]
    valid = y[:, :, None] > y[:, None, :]
    ok = valid.any((1, 2))
    score = (((d > 0) + 0.5 * (d == 0)) * valid).sum((1, 2))
    return float((score[ok] / valid.sum((1, 2))[ok]).mean())


def aliases(b):
    return dict(
        H=b["global"],
        L=b["local"]["C"],
        **b["proposals"],
        CA=b["without_supervision"],
        **{k + "policy": v["chosen"] for k, v in b["choices"].items()},
    )


def directions(s):
    out = []
    for f in sorted(T.glob(f"{s}_traj[0-9]*.json")):
        t = int(f.stem.split("traj")[-1])
        d = read(f.stem)
        p = read(f"{s}_proof{t}")
        for k, m in {**d["methods"], "global-only": d["global_only"]}.items():
            out.append(
                dict(
                    seed=s,
                    step=t,
                    method=k,
                    support=d["support"]["ok"],
                    overlap=np.min(d["support"]["aligned_cosines"]),
                    status=m.get("solution", {}).get("status", "legacy"),
                    trace=m["fit"]["trace"],
                    margin=m["fit"]["margin"],
                    check=m["check"]["margin"],
                    leak=m["check"]["leak"],
                    certified=m["certified"],
                    upper=p["fit" if k != "global-only" else "global"]["relaxed_upper"],
                )
            )
    return sorted(out, key=lambda x: x["step"])


def measurements(s):
    meta = read(f"{s}_scoring")
    assert sha(T / f"{s}_scores.npz") == meta["sha"]
    pilot = read(f"{s}_pilot")
    assert pilot["complete"] and all(pilot["rollback"].values())
    risk = dict(np.load(T / f"{s}_risks.npz"))
    score = dict(np.load(T / f"{s}_scores.npz"))
    matched = read(f"{s}_matched")
    assert matched["parent"] == pilot["blocks"][1]["parents"]["C"]
    if not matched["reuse"]:
        for k, v in np.load(T / f"{s}_matched.npz").items():
            if not k.startswith("risk_"):
                score["matched_" + k] = v
        meta["heads"]["matched"] = matched["safety"]
        pilot["trials"]["matched"] = matched
    tr = np.load(T / "val_truth.npz")
    y = tr["outcomes"]
    goal = tr["goal"]
    initial = tr["initial"]
    move = np.linalg.norm(y[:, :, 2:4] - initial[:, None, 2:4], axis=2) > 5
    large = np.linalg.norm(goal[:, 2:4] - initial[:, 2:4], axis=1) >= 20
    success = y[:, :, 9]
    source = np.arange(len(y))
    coverage = success[:, :32].max(1)
    proxy = score["rgb_target"].astype(float)
    paired = {}
    decisions = []
    results = []
    guards = []
    probes = []
    events = []

    def store(label, domain, row):
        for layer in ["Z", "H"]:
            data = row[layer]
            x = {k: np.mean(data[k]["error"]) for k in ("rotation", "agent", "block")}
            probes.append(
                dict(
                    seed=s,
                    label=label,
                    domain=domain,
                    layer=layer,
                    step=row["step"],
                    **x,
                    spread=data["val_spread"],
                    rank=data["rank"],
                    motion=data["motion_auc"],
                    position_r2=np.mean(data["r2"][2:4]),
                    angle_r2=np.mean(data["r2"][4:]),
                )
            )

    prefix = read(f"{s}_prefix")
    for d in ["physical", "shifted"]:
        rows = {
            r["step"]: r if d == "physical" else read(f"{s}_shift{r['step']}")["row"]
            for r in prefix
        }
        for t, r in rows.items():
            store("prefix", d, r)
        for name, r in pilot["trials"].items():
            store(name, d, r[d])
        for a, b in [(1280, 2304), (2304, 2560)]:
            for layer in ["Z", "H"]:
                first = rows[a][layer]
                last = (rows[b] if b == 2304 else pilot["trials"]["H2"][d])[layer]
                v = {
                    k: boot(np.array(last[k]["error"]) - first[k]["error"])
                    for k in ["rotation", "block", "agent"]
                }
                initial_error = np.mean(first["rotation"]["error"])
                events.append(
                    dict(
                        seed=s,
                        domain=d,
                        layer=layer,
                        start=a,
                        end=b,
                        prior=initial_error,
                        later=np.mean(last["rotation"]["error"]),
                        event=bool(
                            initial_error <= 0.9
                            and v["rotation"]["mean"] >= 0.1
                            and v["agent"]["mean"] <= 0.05
                        ),
                        **{
                            f"{k}_{field}": val
                            for k, x in v.items()
                            for field, val in x.items()
                        },
                    )
                )
    for j, b in enumerate(pilot["blocks"], 1):
        for k, g in b["choices"].items():
            p = b["proposals"][k]
            base = b["global"]
            h = b["local"][k]
            trial = pilot["trials"][p]
            for q, a in g["diff"].items():
                delta = (
                    risk[p + "_" + q] - risk[(h if q == "action" else base) + "_" + q]
                )
                assert abs(a["mean"] - delta.mean()) < 1e-12
            assert g["accepted"] == (g["mask_ok"] and g["protected"] and g["improved"])
            chosen = g["chosen"]
            if not g["accepted"]:
                assert chosen == (h if g["local_ok"] else base)
            for q in ["object", "pusher"]:
                assert (risk[chosen + "_" + q] - risk[base + "_" + q]).mean() <= 0.05
            m = b["design"][b["parents"][k]]["methods"].get(
                {"C": "dynamic", "S": "spectral", "HP": ""}[k]
            )
            proof = read(f"{s}_block{j}_{b['parents'][k]}")
            guards.append(
                dict(
                    seed=s,
                    block=j,
                    method=k,
                    parent=b["parents"][k],
                    proposal=p,
                    chosen=chosen,
                    mask_ok=g["mask_ok"],
                    protected=g["protected"],
                    improved=g["improved"],
                    accepted=g["accepted"],
                    strict=g["strict"],
                    distinct=g["distinct"],
                    distance=b["design"][b["parents"][k]]["distance"],
                    fit=m["fit"]["margin"] if m else None,
                    check=m["check"]["margin"] if m else None,
                    leak=m["check"]["leak"] if m else None,
                    trace=np.trace(trial["mask"]),
                    delta=trial["delta"],
                    bound=proof["fit"]["relaxed_upper"],
                    joint=proof["joint"]["relaxed_upper"],
                    **{q: a["mean"] for q, a in g["diff"].items()},
                )
            )
    for visit, b in enumerate([{}, *pilot["blocks"]]):
        tags = aliases(b) if visit else dict(fork="fork", actions="actions", rgb="rgb")
        if visit:
            tags["same"] = tags["HP"] if visit == 1 else (matched["reuse"] or "matched")
        for arm, name in tags.items():
            q = score[name + "_sw"][:, :32]
            c = score[name + "_constant"][:, :32]
            rules = dict(
                switch=q.argmax(1),
                constant=c.argmax(1),
                moving=q[:, 1:].argmax(1) + 1,
                random=score[name + "_sw"][:, 32:].argmax(1) + 32,
            )
            if name + "_native" in score:
                ref = score[name + "_native"][:, :32].argmin(1)
                rules.update(
                    native=ref,
                    protected=np.where(
                        q.max(1) - q[source, ref] > meta["heads"][name]["threshold"],
                        rules["switch"],
                        ref,
                    ),
                )
            if name + "_fixed" in score:
                rules["fixed"] = score[name + "_fixed"][:, :32].argmax(1)
            err = q - success[:, :32]
            center = err - err.mean(1, keepdims=True)
            bound = np.sqrt(2) * np.linalg.norm(center, axis=1)
            for rule, choice in rules.items():
                win = success[source, choice]
                end = y[source, choice]
                row = dict(
                    seed=s,
                    visit=visit,
                    arm=arm,
                    checkpoint=name,
                    rule=rule,
                    success=win.mean(),
                    small=win[~large].mean(),
                    large=win[large].mean(),
                    idle=(choice % 32 == 0).mean(),
                    coverage=success[
                        :,
                        32 if rule == "random" else 0 : 64 if rule == "random" else 32,
                    ]
                    .max(1)
                    .mean(),
                    block=np.linalg.norm(end[:, 2:4] - goal[:, 2:4], axis=1).mean(),
                    angle=np.abs(
                        np.angle(np.exp(1j * (end[:, 4] - goal[:, 4])))
                    ).mean(),
                    pusher=np.linalg.norm(end[:, :2] - goal[:, :2], axis=1).mean(),
                    proxy=proxy[source, choice].mean(),
                )
                results.append(row)
                if rule != "switch":
                    continue
                assert np.all(coverage - win <= bound + 1e-6)
                decisions.append(
                    dict(
                        **row,
                        rank=auc(q[:, 1:], success[:, 1:32]),
                        motion=auc(score[name + "_motion"][:, :32], move[:, :32]),
                        centered=(center**2).mean(),
                        brier=(err**2).mean(),
                        regret=np.mean(coverage - win),
                        bound=bound.mean(),
                        nonvacuous=int((bound < 1).sum()),
                    )
                )
                paired[visit, arm] = (win, choice, proxy[source, choice], q)
    return (
        guards,
        results,
        decisions,
        events,
        probes,
        paired,
        dict(
            coverage=int(coverage.sum()),
            large=int(large.sum()),
            proxy_mismatch=float((proxy[:, :32] != success[:, :32]).mean()),
            physical_rate=float(success[:, :32].mean()),
            proxy_rate=float(proxy[:, :32].mean()),
            strict=0,
            passed=pilot["pass_pilot"],
            updates=len(read(f"{s}_updates")) * 128,
            seconds=pilot["seconds"],
            peak=pilot["peak"],
        ),
    )


def main():
    assert read("gpu0/partition") == read("gpu1/partition")
    assert (
        sha(T / "val_truth.npz")
        == read("validation")["hashes"][str(T / "val_truth.npz")]
    )
    for s in SEEDS:
        assert read(f"{s}_shift768")["probe_equal"]
        assert len(read(f"{s}_checkpoints")["trials"]) == len(
            read(f"{s}_pilot")["trials"]
        )
        assert read(f"{s}_prefix_gpu")["physical_gpu"] == s - 7510
        assert (
            read(f"{s}_prefix_gpu")["cuda_uuid"] == read(f"{s}_pilot_gpu")["cuda_uuid"]
        )
        assert len(directions(s)) == 32
        assert all(
            len(rows) == 128 and all(np.isfinite(list(r.values())).all() for r in rows)
            for rows in read(f"{s}_updates").values()
        )
    count = 0
    for f in [*T.glob("*_proof*.json"), *T.glob("*_block*.json")]:
        for k, v in read(f.stem).items():
            if k == "sensitivity":
                continue
            proof = verify(v["rows"], v["factors"])
            assert (
                proof["below_threshold"] == v["below_threshold"]
                and abs(proof["upper"] - v["upper"]) < 1e-10
            )
            count += 1
    data = [measurements(s) for s in SEEDS]
    for j, name in enumerate(["guards", "rules", "decisions", "loss_events", "probes"]):
        table(name, [r for d in data for r in d[j]])
    table("directions", [r for s in SEEDS for r in directions(s)])
    pairs = []
    for t in [1, 2]:
        for a, b in [
            ("C", "same"),
            ("C", "S"),
            ("C", "L"),
            ("Cpolicy", "HPpolicy"),
            ("Cpolicy", "H"),
            ("Cpolicy", "R"),
            ("HP", "L"),
            ("R", "H"),
            ("CA", "L"),
            ("S", "HP"),
            ("L", "H"),
            ("C", "H"),
            ("C", "HP"),
        ]:
            x, y = [
                tuple(np.stack(z) for z in zip(*[d[5][t, k] for d in data]))
                for k in (a, b)
            ]
            delta = x[0] - y[0]
            pairs.append(
                dict(
                    visit=t,
                    arm=a,
                    control=b,
                    **boot(delta),
                    wins=int((delta > 0).sum()),
                    losses=int((delta < 0).sum()),
                    changes=int((x[1] != y[1]).sum()),
                    proxy=(x[2] - y[2]).mean(),
                    rms=float(np.sqrt(np.mean((x[3] - y[3]) ** 2))),
                    seed0=delta[0].mean(),
                    seed1=delta[1].mean(),
                )
            )
    table("contrasts", pairs)
    summary = dict(stats=[d[6] for d in data], proofs=count)
    (T / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
