"""Paired replay and inference. No GPU dependencies."""

from .tasks import D, N, C, T, distances
import numpy as np
import pandas as pd
from scipy.stats import rankdata, binomtest
import json

A = D.parent
SEEDS = range(4200, 4210)
METHODS = ["A", "E", "H1", "spectral", "CPA"]
RULES = ["native", "constant", "switch", "protected"]
METRICS = ["success", "regret", "pusher", "angle", "pose", "travel"]
MARGINS = [0.0, 0.05, 0.15, 0.30]


def read(name):
    return json.loads((D / name).read_text())


def rank_auc(x, y):
    y = np.asarray(y, bool)
    m = y.sum()
    return (
        (rankdata(x.ravel())[y.ravel()].sum() - m * (m + 1) / 2) / (m * (y.size - m))
        if 0 < m < y.size
        else np.nan
    )


def validate():
    meta = read("tasks.json")
    prev = json.loads((A.parent / "pusht/evidence/split.json").read_text())
    assert len(set(meta["episodes"])) == N + C + T and not set(meta["episodes"]) & set(
        prev["episodes"]
    )
    devices = [meta["device"], read("weights.json")["device"], read("fit_device.json")]
    assert {d["physical_gpu"] for d in devices} == {0} and len(
        {d["cuda_uuid"] for d in devices}
    ) == 1
    hashes = read("weights.json")["hashes"]
    f = json.loads((A.parents[1] / "gate2a4/finals.json").read_text())
    assert len(hashes) == 70
    for k, v in hashes.items():
        expected = (
            f[k]["weights"]
            if k in f
            else json.loads((A.parent / f"pusht/evidence/{k}.json").read_text())["sha"]
        )
        assert v == expected
    print("Verified 70 weight hashes, one GPU 0 UUID, 1024 distinct source episodes")
    proxy = []
    for split in ["fit", "test"]:
        inp = np.load(D / (split + ".npz"))
        truth = np.load(D / (split + "_truth.npz"))
        y = truth["outcomes"]
        assert y.shape == ((N + C, 32, 10) if split == "fit" else (T, 64, 10))
        assert np.isfinite(y).all() and np.isfinite(inp["actions"]).all()
        d = distances(y, truth["goal"][:, None])
        hit = (d[..., 0] < 20) & (d[..., 1] < np.pi / 9)
        assert np.array_equal(hit, y[..., 9])
        v = distances(inp["visible"], inp["target"][:, None])
        labs = inp["labels"]
        assert np.array_equal(labs[..., 0], (v[..., 0] < 20) & (v[..., 1] < np.pi / 9))
        motion = distances(y, truth["initial"][:, None])[..., 3] > 5
        parts = (
            [("fit", slice(N), slice(None)), ("cal", slice(N, None), slice(None))]
            if split == "fit"
            else [
                ("goal", slice(None), slice(32)),
                ("random", slice(None), slice(32, None)),
            ]
        )
        for name, r, c in parts:
            h = hit[r, c]
            vis = labs[r, c, 0]
            proxy.append(
                dict(
                    bank=name,
                    count=h.size,
                    starts=len(h),
                    coverage=h.max(1).mean(),
                    hit=h.mean(),
                    rgb_success=vis.mean(),
                    disagree=(vis != h).mean(),
                    false_positive=(vis & ~h).mean(),
                    false_negative=(~vis & h).mean(),
                    pusher=(d[r, c, 2] < 20).mean(),
                    motion_mismatch=(motion[r, c] != labs[r, c, 3]).mean(),
                )
            )
    pd.DataFrame(proxy).to_csv(A / "proxy.csv", index=False)
    assert np.allclose(y[:, 0], y[:, 32])
    print("Verified 40960 simulator outcomes, paired zero commands and proxy events")


def rows():
    inp = dict(np.load(D / "test.npz"))
    truth = dict(np.load(D / "test_truth.npz"))
    cal_labels = np.load(D / "fit.npz")["labels"][N:, :, 0]
    y = truth["outcomes"]
    d = distances(y, truth["goal"][:, None])
    ix = np.arange(T)
    target = distances(truth["initial"], truth["goal"])[:, 3]
    tables = []
    calibration = []
    scores = []
    for seed in SEEDS:
        for key in METHODS + ["actions", "rgb"]:
            tag = f"{seed}_{key}"
            rec = read(tag + ".json")
            raw = dict(np.load(D / (tag + ".npz")))
            assert all(np.isfinite(v).all() for v in raw.values())
            q = raw["score"][:, :32]
            assert q.shape == (T, 32, 13)
            assert len(rec["loss"]) == 16 and np.isfinite(rec["loss"]).all()
            gate = q[:, :, 12]
            np.testing.assert_allclose(
                q[:, :, 0], q[:, :, 6] * (1 - gate) + q[:, :, 9] * gate, atol=2e-7
            )
            p = q[:, :, 0]
            choice = p.argmax(1)
            rules = {"switch": choice}
            if key in METHODS:
                cal = raw["cal"][:, :, 0]
                ref = raw["calnative"].argmin(1)
                best = cal.argmax(1)
                ci = np.arange(C)
                options = []
                for m, refdata in zip(MARGINS, rec["tests"]):
                    cand = np.where(cal[ci, best] - cal[ci, ref] > m, best, ref)
                    a = cal_labels[ci, cand].astype(int) - cal_labels[ci, ref].astype(
                        int
                    )
                    w, l = int((a > 0).sum()), int((a < 0).sum())
                    prob = (
                        binomtest(w, w + l, 0.5, alternative="greater").pvalue
                        if w + l
                        else 1.0
                    )
                    assert (
                        w == refdata["wins"]
                        and l == refdata["losses"]
                        and abs(prob - refdata["p"]) < 1e-9
                    )
                    if prob <= 0.05 / 200:
                        options.append((w - l, m))
                margin = max(options, key=lambda x: x[0])[1] if options else 2.0
                assert rec["threshold"] == margin
                base = raw["native"][:, :32].argmin(1)
                safe = np.where(p[ix, choice] - p[ix, base] > margin, choice, base)
                rules.update(
                    native=base,
                    constant=q[:, :, 3].argmax(1),
                    protected=safe,
                    random=raw["native"][:, 32:].argmin(1) + 32,
                )
                calibration.append(
                    dict(
                        seed=seed,
                        method=key,
                        margin=margin,
                        passed=bool(options),
                        changed=(base != safe).mean(),
                        mins=min(v["p"] for v in rec["tests"]),
                    )
                )
            else:
                base = choice
            hit = y[:, :32, 9]
            moved = distances(y[:, :32], truth["initial"][:, None])[..., 3] > 5
            for h, pred in [("switch", p), ("constant", q[:, :, 3])]:
                scores.append(
                    dict(
                        method=key,
                        seed=seed,
                        rule=h,
                        brier=np.square(pred - hit).mean(),
                        pooled_auc=rank_auc(pred, hit),
                        gate_motion_auc=rank_auc(gate, moved),
                        gate_contact_auc=rank_auc(gate, y[:, :32, 8]),
                        mean_gate=gate.mean(),
                        base_rate=moved.mean(),
                        mean_score=pred.mean(),
                        upper_error=np.abs(pred - hit).max(1).mean(),
                        chosen_disagreement=(
                            hit[ix, pred.argmax(1)]
                            != inp["labels"][ix, pred.argmax(1), 0]
                        ).mean(),
                    )
                )
            for name, c in rules.items():
                sl = slice(32, None) if name == "random" else slice(32)
                h = y[:, sl, 9]
                j = d[ix, c]
                pos = j[:, 0]
                success = y[ix, c, 9]
                before = y[ix, base, 9]
                raw_score = (
                    -raw["native"][:, sl]
                    if name in ("native", "random")
                    else q[:, :, 3 if name == "constant" else 0]
                )
                # rank of first success in decreasing-score order, normalized pairwise AUC
                r = rankdata(raw_score, axis=1)
                k = h.sum(1)
                auc = ((r * h).sum(1) - k * (k + 1) / 2) / np.where(
                    (k > 0) & (k < 32), k * (32 - k), np.nan
                )
                if name == "protected":
                    auc[:] = np.nan
                tables.append(
                    pd.DataFrame(
                        dict(
                            seed=seed,
                            method=key,
                            rule=name,
                            task=ix,
                            choice=c,
                            success=success,
                            possible=h.max(1),
                            target=target,
                            position=pos,
                            pose=(j[:, 3] < 20) & (j[:, 1] < np.pi / 9),
                            pusher=j[:, 2],
                            angle=j[:, 1],
                            block=j[:, 3],
                            regret=j[:, 3] - d[:, sl, 3].min(1),
                            pusher_hit=j[:, 2] < 20,
                            travel=y[ix, c, 7],
                            improved=success > before,
                            lost=success < before,
                            changed=c != base,
                            within_auc=auc,
                            proxy=inp["labels"][ix, c, 0],
                        )
                    )
                )
    pd.DataFrame(calibration).to_csv(A / "calibration.csv", index=False)
    pd.DataFrame(scores).to_csv(A / "scoring.csv", index=False)
    df = pd.concat(tables, ignore_index=True)
    assert len(df) == 27 * 10 * T
    df.to_csv(
        A / "decisions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    cols = "success possible pose pusher angle block regret pusher_hit travel improved lost changed within_auc proxy".split()
    per = df.groupby(["method", "rule", "seed"])[cols].mean()
    per["conversion"] = per.success / per.possible
    per.to_csv(A / "seeds.csv")
    per.groupby(level=[0, 1]).mean().to_csv(A / "summary.csv")
    df.assign(mobile=df.target >= 20).groupby(["mobile", "method", "rule"])[
        cols
    ].mean().to_csv(A / "motion.csv")
    print("Replayed", len(df), "decisions, all 200 calibration comparisons")
    return df


def contrasts(df):
    x = {
        (m, h): g.sort_values(["seed", "task"])[METRICS]
        .to_numpy(float)
        .reshape(10, T, -1)
        for (m, h), g in df.groupby(["method", "rule"])
    }
    pairs = [("CPA", h, m, h) for m in ["H1", "spectral", "E", "A"] for h in RULES]
    pairs += [
        (m, h, m, k)
        for m in METHODS
        for h, k in [
            ("switch", "constant"),
            ("switch", "native"),
            ("protected", "native"),
            ("native", "random"),
        ]
    ]
    pairs += [("CPA", "switch", m, "switch") for m in ["rgb", "actions"]]
    diffs = []
    names = []
    for m, h, n, k in pairs:
        diffs.extend((x[m, h] - x[n, k]).transpose(2, 0, 1))
        names.extend([(f"{m}.{h} - {n}.{k}", a) for a in METRICS])
    p = df[df.method == "A"].pivot(
        index=["seed", "task"], columns="rule", values="possible"
    )
    diffs.append((p.native - p.random).to_numpy().reshape(10, T))
    names.append(("goal - random", "possible"))
    v = np.stack(diffs)
    rng = np.random.default_rng(612730)
    sw = rng.multinomial(10, np.ones(10) / 10, 10000) / 10
    tw = rng.multinomial(T, np.ones(T) / T, 10000) / T
    draws = np.empty((len(v), len(sw)))
    for i in range(0, len(v), 8):
        draws[i : i + 8] = np.einsum("st,bst->bs", tw, sw @ v[i : i + 8])
    mean = v.mean((1, 2))
    se = draws.std(1, ddof=1)
    crit = np.quantile(
        np.max(
            abs((draws - mean[:, None]) / np.where(se > 1e-12, se, np.inf)[:, None]), 0
        ),
        0.95,
    )
    tab = pd.DataFrame(names, columns=["contrast", "metric"])
    tab = tab.assign(
        mean=mean, se=se, lo=mean - crit * se, hi=mean + crit * se, critical=crit
    )
    tab.to_csv(A / "intervals.csv", index=False)
    print("Simultaneous contrasts", len(tab), "critical", crit)


if __name__ == "__main__":
    validate()
    contrasts(rows())
