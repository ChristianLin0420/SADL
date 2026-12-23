"""Rebuild summary tables from the verified archive. CIs are descriptive."""

import sys, json, glob, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

V = Path(sys.argv[1])
E = V / "evidence"
O = Path("docs/mh_peira/conditional/feedback")
split = json.loads((O.parent / "pusht/evidence/split.json").read_text())
seeds = [3072, 3073, 3074]


def write(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(O / (name + ".csv"), index=False, float_format="%.8g")
    return df


def save_id():
    items = []
    for q in sorted(V.rglob("*")):
        if not q.is_file() or q.is_symlink() or " " in q.name or q.name.startswith("."):
            continue
        items.append(
            (
                str(q.relative_to(V)),
                q.stat().st_size,
                hashlib.sha256(q.read_bytes()).hexdigest(),
            )
        )
    write("archive", [dict(path=k, bytes=n, sha256=h) for k, n, h in items])
    for name in ("SADL", "LeWM"):
        for m in json.loads((O / (name + ".json")).read_text())["siblings"]:
            k = m["rfilename"]
            if "lfs" not in m:
                continue
            path = V / "hf" / ("lewm" if name == "LeWM" else "") / k
            if path.exists():
                assert (
                    hashlib.sha256(path.read_bytes()).hexdigest() == m["lfs"]["sha256"]
                )


def native():
    rows = []
    runs = []
    keys = {}
    for p in sorted((V / "run").glob("*/evaluation.txt.json")):
        a = json.loads(p.read_text())
        name = p.parent.name.rsplit("_seed", 1)[0]
        k = a["seed"]
        acts = a["episodes"]
        assert len(acts) == 100
        pairs = [(q["episode"], q["start_step"]) for q in acts]
        assert keys.setdefault(k, pairs) == pairs
        assert (
            a["eval_budget"] == 50
            and a["goal_offset_steps"] == 25
            and a["action_block"] == 5
        )
        t = a["metrics"]["solver_timing"]
        assert t["num_solves"] == 2
        cem = bool(a["solver_trace"]["candidate_sequences"])
        if cem:
            assert not a["actor_warmstart_effective"]
        for j, b in enumerate(acts):
            rows.append(
                dict(
                    name=name,
                    seed=k,
                    slot=j,
                    episode=b["episode"],
                    start=b["start_step"],
                    hit=int(b["success"]),
                    seen=int(b["episode"] in split["episodes"][:1024]),
                )
            )
        runs.append(
            dict(
                name=name,
                seed=k,
                planner="CEM" if cem else "Direct",
                success=sum(int(b["success"]) for b in acts),
                candidates=a["solver_trace"]["candidate_sequences"],
                calls=a["solver_trace"]["get_cost_calls"],
                seconds=a["eval_total_time"],
                solves=t["num_solves"],
                gpu=a["process"]["env"]["CUDA_VISIBLE_DEVICES"],
            )
        )
    df = write("native_trials", rows)
    write("native_runs", runs)
    table = []
    for key, g in df.groupby("name"):
        table.append(
            dict(
                name=key,
                n=len(g),
                hit=g.hit.sum(),
                success=g.hit.mean(),
                seen=g.seen.sum(),
                unseen_success=g.hit[g.seen == 0].mean(),
            )
        )
    write("native", table)
    return df


def exposure():
    rows = []
    for seed in seeds:
        for arm in ["press", "ordinary"]:
            key = f"exp{seed}_{arm}"
            q = np.load(E / f"{key}_selection.npz")
            for step in [0, 96, 160]:
                d = np.load(
                    E / (f"{key}_{step}.npz" if step else f"exp{seed}_press_0.npz")
                )
                rows.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        step=step,
                        command=q["command"].mean(),
                        arm_motion=q["motion"][:, 0].mean(),
                        block_motion=q["motion"][:, 1].mean(),
                        **{k: d[k].mean() for k in d.files},
                        half1=d["rotation"][:12].mean(),
                        half2=d["rotation"][12:].mean(),
                    )
                )
    write("exposure", rows)
    rows = []
    for p in sorted([*E.glob("adapt*.npz"), *E.glob("short*.npz")]):
        d = np.load(p)
        logs = np.load(p.with_suffix(".npy"))
        r = dict(name=p.stem, seconds=logs[-1, -1], **{k: d[k].mean() for k in d.files})
        if p.stem.startswith("adapt"):
            r.update(
                point_start=logs[:8, 5].mean(),
                point_end=logs[-8:, 5].mean(),
                diff_start=logs[:8, 6].mean(),
                diff_end=logs[-8:, 6].mean(),
            )
            if p.stem.endswith("_cpa"):
                for ix in [0, 31, 63]:
                    r[f"encoder_{ix}"] = logs[ix, 9]
                    r[f"actor_{ix}"] = logs[ix, 10]
        else:
            del r["bc"]
            r.update(gate=logs[-1, 3], pred=logs[-1, 0], slow=logs[-1, 2])
        rows.append(r)
    write("training", rows)


def pick(h, idx):
    return np.take_along_axis(h, idx[..., None], axis=-1)[..., 0]


def score(h, p, t):
    a = pick(h, p.argmin(-1))
    b = pick(h, t.argmin(-1))
    return dict(
        pred=a.mean(),
        actual=b.mean(),
        gain=(b & ~a).mean(),
        lost=(a & ~b).mean(),
        agree=(p.argmin(-1) == t.argmin(-1)).mean(),
    )


def branch(tag):
    files = sorted(E.glob(tag + "_9????.npz"))
    assert len(files) == (512 if tag == "fit" else 256)

    def collect(k):
        return np.stack([np.load(f)[k] for f in files])

    n = len(files)
    hits = collect("hit")
    h = hits.any(-1)
    states = collect("states")
    goal = collect("goal")
    pos = np.linalg.norm(states[..., :4] - goal[:, None, None, None, :4], axis=-1)
    angle = abs(states[..., 4] - goal[:, None, None, None, 4])
    valid = (pos < 20) & (np.minimum(angle, 2 * np.pi - angle) < np.pi / 9)
    assert not (valid & ~(hits > 0)).any()
    a = collect("actions")
    cnt = h.sum(1).max(1)
    cover = h.any(-1)
    conf = cover.all(1) & ~h.all(1).any(1)
    own = h[:, [0, 1], [0, 1]]
    center = np.square(a - a.mean(1, keepdims=True)).mean((-1, -2)).argmin(1)
    low = np.square(a).mean((-1, -2)).argmin(1)
    assert (low == 2).all()
    r = dict(
        id=[int(p.stem[-5:]) for p in files],
        conflict=conf.astype(int),
        covered=cover.mean(1),
        shared=cnt / 2,
        own=own.mean(1),
        both=own.all(1).astype(int),
        nearest=h[np.arange(n), :, center].mean(1),
        idle=h[:, :, 2].mean(1),
        uniform=h.mean((1, 2)),
        end=valid[:, [0, 1], [0, 1], -1].mean(1),
        swapped=h[:, [0, 1], [1, 0]].mean(1),
    )
    assert np.array_equal(cover.sum(1) - cnt, conf.astype(int))
    z = collect("embedding")
    first = collect("first").reshape(n, 2, 16, -1)
    pred = collect("pred").reshape(n, 2, 16, -1)
    cost = lambda y: np.square(y - z[:, 2:, None, :]).mean(-1)
    for name, y in [("pred", pred), ("actual", first)]:
        r[name] = pick(h, cost(y).argmin(-1)).mean(1)
    for j in [1, 2, 4, 6, 8, 10]:
        wins = hits[..., :j].any(-1)
        r[f"needs_{j*5}"] = (wins.any(-1).all(1) & ~wins.all(1).any(1)).astype(int)
        r[f"coverage_{j*5}"] = wins.any(-1).mean(1)
    # In a binary bank only disjoint feasible sets require separation.
    assert abs(a).max() <= 1
    dist = np.sqrt(np.square(a[:, :, None] - a[:, None]).mean((-1, -2)))
    dmin = np.where(h[:, 0, :, None] & h[:, 1, None, :], dist, np.inf).min((1, 2))
    r["min_required"] = np.where(conf, dmin, 0)
    r["actor_distance"] = dist[:, 0, 1]
    r["gamma_actor"] = 0.5 * (r["min_required"] > r["actor_distance"])
    assert (r["gamma_actor"] <= r["covered"] - r["own"]).all()
    frame = write(tag, pd.DataFrame(r))
    print(
        tag, "n", n, "conflict", conf.sum(), frame.mean().iloc[2:13].round(4).to_dict()
    )
    np.savez_compressed(O / (tag + "_hits.npz"), hits=hits, actions=a)
    return h, conf


def forward(h):
    rows = []
    for p in sorted(E.glob("forward_*.npy")):
        q = np.load(p)
        assert np.isfinite(q).all()
        a, b, err, ed, vt, vp = np.moveaxis(q, -1, 0)
        rows.append(
            dict(
                name=p.stem[8:],
                **score(h, a, b),
                effect_R2=1 - ed.sum() / vt.sum(),
                effect_scale=np.sqrt(vp.sum() / vt.sum()),
                alignment=(vt.sum() + vp.sum() - ed.sum())
                / (2 * np.sqrt(vt.sum() * vp.sum())),
                mse=err.mean(),
            )
        )
    if rows:
        write("forward", rows)


def diagnostics():
    for p in sorted(E.glob("test*.npz")):
        d = np.load(p)
        assert d["hit"].shape == (1076, 10) and np.isfinite(d["a"]).all()
        key = p.stem[4:]
        yield (int(key[:4]), key[5:]), d


def feedback(fresh):
    tests = dict(diagnostics())
    rows = []
    raw = {}
    for (s, name), d in tests.items():
        key = f"{s}_{name}"
        h = d["hit"].any(-1)
        x = h[:512].reshape(-1, 2)
        raw[key] = h
        own = tests[s, "ref"]["hit"].any(-1)
        row = dict(
            seed=s,
            arm=name,
            fresh=x.mean(),
            both=x.all(1).mean(),
            rotation=x[::2].mean(),
            translation=x[1::2].mean(),
            enriched=h[512:564].mean(),
            enriched_both=h[512:564].reshape(-1, 2).all(1).mean(),
            expert=h[564:820].mean(),
            cross=h[820:].mean(),
            won=(h[:512] & ~own[:512]).sum(),
            lost=(own[:512] & ~h[:512]).sum(),
            action_delta=abs(d["a"][:512, 0] - tests[s, "ref"]["a"][:512, 0]).mean(),
        )
        path = E / f"prefix_{key}.npy"
        if path.exists():
            y = np.load(path).any(-1)
            if key == "3072_ref":
                assert np.array_equal(y, h[:512])
            row.update(prefix=y.mean(), prefix_both=y.reshape(-1, 2).all(1).mean())
        if fresh is not None:
            win, mask = fresh
            row.update(
                conflict=x[mask].mean(),
                conflict_both=x[mask].all(1).mean(),
                other=x[~mask].mean(),
            )
            if key == "3072_ref":
                b = win[:, [0, 1], [0, 1]]
                print("reference five-action batch replay mismatches", np.sum(x != b))
        rows.append(row)
    write("feedback", rows)
    np.savez_compressed(O / "feedback_hits.npz", **raw)
    return raw


def contrasts(df, raw, fresh):
    rng = np.random.default_rng(20261223)
    rows = []

    def report(metric, k, a, b):
        if a.shape != b.shape or a.shape[0] != 3:
            return
        z = (a.astype(float) - b.astype(float)) * 100
        n = z.shape[1]
        M = rng.integers(3, size=(10000, 3))
        J = rng.integers(n, size=(10000, n))
        boot = z[M[:, :, None], J[:, None, :]].mean((1, 2))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(
            dict(
                panel=metric,
                against=k,
                n=n,
                cpa=100 * a.mean(),
                control=100 * b.mean(),
                delta=z.mean(),
                lo=lo,
                hi=hi,
                gained=((a > b)).sum(),
                lost=((a < b)).sum(),
                **dict(zip(map(str, seeds), z.mean(1))),
            )
        )

    def mat(name):
        return np.stack([raw[f"{s}_{name}"] for s in seeds])

    for k in [
        "ref",
        "continue",
        "weighted",
        "actor",
        "head",
        "body",
        "vision",
        "nonvision",
    ]:
        if all(f"{s}_{t}" in raw for s in seeds for t in ["cpa", k]):
            for m in ["fresh", "joint", "enriched", "expert", "cross"] + (
                ["conflict", "other"] if fresh is not None else []
            ):

                def panel(y):
                    q = y[:, :512].reshape(3, 256, 2)
                    if m in ("conflict", "other"):
                        return q[:, fresh[1] if m == "conflict" else ~fresh[1]].mean(2)
                    return dict(
                        fresh=q.mean(2),
                        joint=q.all(2),
                        enriched=y[:, 512:564].reshape(3, 26, 2).mean(2),
                        expert=y[:, 564:820],
                        cross=y[:, 820:],
                    )[m]

                report(m, k, panel(mat("cpa")), panel(mat(k)))
        if k in ["head", "body", "vision", "nonvision"]:
            continue
        for method, n in [("direct", 300), ("cem", 100)]:

            def suite(arm):
                def one(s):
                    name = (
                        ("sadl" if method == "direct" else "pure") + str(s)
                        if arm == "ref"
                        else f"{method}adapt{s}_{arm}"
                    )
                    return (
                        df[df.name == name].sort_values(["seed", "slot"]).hit.to_numpy()
                    )

                return [one(s) for s in seeds]

            if all(len(t) == n for t in suite(k) + suite("cpa")):
                a, b = map(np.stack, [suite("cpa"), suite(k)])
                report(method, k, a, b)
                clean = (
                    df[df.name == "sadl3072"]
                    .sort_values(["seed", "slot"])
                    .seen.to_numpy()[:n]
                    == 0
                )
                report(method + "_unseen", k, a[:, clean], b[:, clean])
    if rows:
        write("contrasts", rows)


if __name__ == "__main__":
    if "hash" in sys.argv:
        save_id()
    df = native()
    exposure()
    h, _ = branch("pilot")
    forward(h)
    branch("fit")
    fresh = branch("fresh") if len(list(E.glob("fresh_9????.npz"))) == 256 else None
    raw = feedback(fresh)
    contrasts(df, raw, fresh)
