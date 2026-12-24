"""Derive all tables from locked GPU outputs. Rates are fractions unless labeled pp."""

from pathlib import Path
import numpy as np, pandas as pd, hashlib, itertools, math, sys, json

W = Path(sys.argv[1])
O = W / "out"
H = Path("docs/mh_peira/conditional/repair")


def write(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(H / (name + ".csv"), index=False, float_format="%.9g")
    return df


def load(key):
    return dict(np.load(O / (key + ".npz")))


def won(y, s):
    return np.take_along_axis(y, s.argmax(-1)[..., None], -1)[..., 0]


def arrays(ls):
    return {k: np.stack([v[k] for v in ls]) for k in ls[0]}


from functools import lru_cache


@lru_cache(None)
def draws(N):
    rng = np.random.default_rng(7711)
    seeds = rng.multinomial(3, [1 / 3] * 3, 5000) / 3
    roots = rng.multinomial(N, np.ones(N) / N, 5000) / N
    return seeds, roots


def intervals(d):
    seeds, roots = draws(d.shape[-1])
    return np.percentile(np.einsum("ij,jk,ik->i", seeds, d, roots) * 100, [2.5, 97.5])


def check():
    missing = []
    for line in (W / "manifest.sha256").read_text().splitlines():
        digest, file = line.split()
        p = W / file
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            missing.append(file)
    print("archive mismatches", len(missing), missing[:10])
    assert not missing
    (H / "manifest.sha256").write_bytes((W / "manifest.sha256").read_bytes())
    assert all(p.read_text().strip() == "0" for p in (W / "logs").glob("*.status"))
    write(
        "workers",
        [
            dict(worker=p.stem, **json.loads(p.read_text()))
            for p in sorted(W.glob("*.json"))
        ],
    )


def swaps():
    cells = []
    contrib = []
    errors = []
    gap = []
    for i in range(36):
        f = load(f"f{i:02}")
        seed = i % 18 // 6
        bal = i // 18
        if not bal:
            assert sum(f["mismatch" + a] + f["drift" + a] for a in "01") == 0
        if i % 6 != 5:
            continue
        e = load("heads" + str(3 * bal + seed))
        if not bal:
            gap.append(np.concatenate([e[f"gap{b}"] for b in range(5)]).mean(0))
        for dom, sl in [("native", slice(0, 256)), ("paired", slice(256, None))]:
            orig = won(f["y"], f["s000"])[sl]
            info = dict(domain=dom, balanced=bal, seed=3072 + seed)
            for b in "01":
                a, c = f["err" + b][sl].mean(0)
                errors.append(
                    dict(**info, weight=1 if b == "0" else 0.1, context=a, effect=c)
                )
            for n, src, labels in [
                (3, f, ["mean", "contrast", "reader"]),
                (4, e, ["mean", "contrast", "late", "early"]),
            ]:
                rates = {}
                for bits in itertools.product([0, 1], repeat=n):
                    name = "s" + "".join(map(str, bits))
                    s = src[name]
                    win = won(f["y"], s)[sl]
                    early = won(f["h"], s)[sl]
                    rates[bits] = win.mean()
                    cells.append(
                        dict(
                            **info,
                            cell=name,
                            success=win.mean(),
                            early=early.mean(),
                            late=(win - early).mean(),
                            rescues=(win > orig).sum(),
                            harms=(win < orig).sum(),
                        )
                    )
                for r, label in enumerate(labels):
                    val = sum(
                        (rates[b[:r] + (1,) + b[r + 1 :]] - v)
                        / (n * math.comb(n - 1, sum(b)))
                        for b, v in rates.items()
                        if b[r] == 0
                    )
                    contrib.append(
                        dict(**info, n=n, component=label, delta_pp=100 * val)
                    )
    write("swaps", cells)
    write("attribution", contrib)
    write("errors", errors)
    write(
        "refit",
        pd.DataFrame(
            gap,
            columns=[
                "prediction_gap",
                "crossfit_mse",
                "in_sample_mse",
                "crossfit_win",
                "in_sample_win",
            ],
        ).assign(seed=[3072, 3073, 3074]),
    )


def teacher():
    res = []
    curves = []
    for limit in [128, 1024]:
        for seed in range(3):
            rows = [np.load(O / f"g{limit}_{6*seed+l:02}.npz") for l in range(5)]
            v = {
                k: np.concatenate([r[k] for r in rows])
                for k in rows[0]
                if k != "mean_u"
            }
            for dom, sl in [("native", v["te"] < 1280), ("paired", v["te"] >= 1280)]:
                d = {k: a[sl] for k, a in v.items()}
                b = d["orig"]
                y = d["y"]
                mixed = np.ptp(y, axis=1) > 0
                info = dict(limit=limit, seed=3072 + seed, domain=dom)
                for key in [
                    "ref",
                    "orig",
                    "full",
                    "mean_end",
                    "mean_oracle",
                    "mean_win",
                    "protect_win",
                    "relaxed_win",
                ]:
                    s = d[key]
                    k = key.split("_")[0]
                    vfy = key.endswith("win")
                    res.append(
                        dict(
                            **info,
                            method=key,
                            N=len(s),
                            success=s.mean(),
                            rescues=(s > b).sum(),
                            harms=(s < b).sum(),
                            possible=(y.max(1) > b).sum(),
                            mixed=mixed.sum(),
                            verified=d[k + "_valid"].sum() if vfy else None,
                            uncovered=(
                                ((b == 1) & mixed & ~d[k + "_valid"]).sum()
                                if vfy
                                else None
                            ),
                            max_sse_delta=d[k + "_dist"].max() if vfy else None,
                            max_drift=d[k + "_drift"].max() if vfy else None,
                        )
                    )
                for m in [0.00999, 0.02, 0.05, 0.1, 0.2, 0.4]:
                    curves.append(
                        dict(
                            **info,
                            threshold=m,
                            coverage=(
                                d["mean_valid"] & (d["mean_m"] >= m) & (b == 0)
                            ).sum()
                            / (y.max(1) > b).sum(),
                        )
                    )
    write("teacher", res)
    write("margins", curves)


if __name__ == "__main__":
    check()
    swaps()
    teacher()


def reversal(a, b):
    a = a.reshape(-1, 2, 8)
    b = b.reshape(-1, 2, 8)
    return np.c_[a[:, 0], b[:, 0]], np.c_[b[:, 1], a[:, 1]]


def students():
    def read(key):
        return arrays([load(key.format(i)) for i in range(3)])

    f = arrays([load(f"f{i:02}") for i in (5, 11, 17)])
    old = arrays([load(f"../../continuation/out/t{i:02}") for i in (5, 11, 17)])
    assess = read("assessment{}")
    traces = []
    for q in range(6):
        rep = load("replay" + str(q))
        if q < 3:
            for k in rep:
                if k.endswith(("_fixed", "_duplicate")):
                    assess.setdefault(k, []).append(rep[k])
        for l, z in enumerate(rep["trace"]):
            traces.append(
                dict(
                    method=["paired", "unpaired"][q // 3],
                    seed=q % 3 + 3072,
                    step=l * 16,
                    drift=float(rep["delta"]),
                    reg=z[0],
                    hinge=z[1],
                    cos=z[2],
                    total=z[3],
                    mse=z[4],
                    loss=z[5],
                )
            )
    write("replay", traces)
    for k, v in assess.items():
        if isinstance(v, list):
            assess[k] = np.stack(v)
    heads = read("heads{}")
    fit = read("fit{}")
    y = f["y"]
    h = f["h"]
    base = assess["base"]
    easy = assess["easy"][0, :256].astype(bool)
    assert np.array_equal(y, assess["y"]) and np.array_equal(y, old["y"])
    scores = {
        "release": np.broadcast_to(-np.arange(8), y.shape),
        "reader": base,
        "swap": f["s010"],
        "teacher": assess["s"],
    }
    for k in old:
        if k.endswith(("_dist", "_raw", "_factor")):
            scores[k] = old[k]
    logs = []
    tests = []
    diag = []
    reverse = []
    examples = []
    raw = {}
    for prefix in ["result", "extra"]:
        for file in sorted(O.glob(prefix + "0_*.npz")):
            k = file.stem.split("_", 1)[1]
            v = read(prefix + "{}_" + k)
            assert np.array_equal(y, v["y"])
            scores[k] = v["s"]
            raw[k] = v
    corrected = []
    for file in sorted(O.glob("correct0_*.npz")):
        k = file.stem.split("_", 1)[1]
        corrected.append(k)
        v = read("correct{}_" + k)
        assert np.array_equal(y, v["y"])
        for obj in (scores, raw, heads, fit):
            if k in obj:
                obj["legacy_" + k] = obj.pop(k)
        for sub in ("fixed", "duplicate"):
            assess["legacy_" + k + "_" + sub] = assess[k + "_" + sub]
            assess[k + "_" + sub] = v[sub]
        raw[k] = v
        scores[k] = v["s"]
        heads[k] = v["align"]
        for i, t in enumerate(v["trace"]):
            for l, z in enumerate(t):
                traces.append(
                    dict(
                        method="correct_" + k,
                        seed=3072 + i,
                        step=l * 16,
                        drift=None,
                        reg=z[0],
                        hinge=z[1],
                        cos=z[2],
                        total=z[3],
                        mse=z[4],
                        loss=z[5],
                    )
                )
    assert len(corrected) == 11
    write("replay", traces)
    wins = {k: won(y, s) for k, s in scores.items()}
    for k, s in scores.items():
        win = wins[k]
        e = won(h, s)
        b = wins["reader"]
        ref = wins["release"]
        primary = k in fit
        if k in raw:
            v = raw[k]
            audit = fit[k] if primary else v["audit"]
            assert np.array_equal(audit[:, 3072:, 1], win)
            if "diag" in v:
                for seed, z in enumerate(v["diag"]):
                    diag.append(
                        dict(
                            method=k,
                            seed=3072 + seed,
                            reg=z[:, 0].mean(),
                            hinge=z[:, 1].mean(),
                            ratio=z[:, 1].mean() / z[:, 0].mean(),
                            scale=z[:, 2].mean(),
                        )
                    )
        if k in ("reader",) or k in raw:
            for seed in range(3):
                A, B = reversal(y[seed, 256:], assess["crosslabels"][seed])
                l, r = reversal(
                    s[seed, 256:],
                    assess["crossbase" if k == "reader" else k + "_fixed"][seed],
                )
                mask = (A > B)[:, :, None] & (A < B)[:, None, :]
                diff = l - r
                ok = diff[:, :, None] > diff[:, None, :]
                num = mask.sum((1, 2))
                sel = num > 0
                acc = (mask & ok).sum((1, 2))[sel] / num[sel]
                reverse.append(
                    dict(
                        method=k,
                        seed=3072 + seed,
                        eligible=sel.sum(),
                        comparisons=num.sum(),
                        accuracy=acc.mean() if len(acc) else None,
                    )
                )
        for dom, sl in [
            ("native", slice(0, 256)),
            ("paired", slice(256, None)),
            ("easy", np.where(easy)[0]),
        ]:
            a = win[:, sl]
            m = b[:, sl]
            z = e[:, sl]
            p = y[:, sl]
            for control in [
                "reader",
                "center",
                "release",
                "unpaired",
                "unpaired_off",
                "paired",
            ]:
                delta = a - wins[control][:, sl]
                if dom == "paired":
                    delta = delta.reshape(3, -1, 2).mean(2)
                lo, hi = intervals(delta)
                tests.append(
                    dict(
                        method=k,
                        domain=dom,
                        control=control,
                        delta_pp=delta.mean() * 100,
                        lo=lo,
                        hi=hi,
                    )
                )
            if dom == "easy":
                continue
            mixed = np.ptp(p, axis=2) > 0
            for i in range(3):
                row = dict(
                    domain=dom,
                    method=k,
                    seed=3072 + i,
                    N=a.shape[1],
                    success=a[i].mean(),
                    early=z[i].mean(),
                    late=(a[i] - z[i]).mean(),
                    rescues=(a[i] > m[i]).sum(),
                    harms=(a[i] < m[i]).sum(),
                    early_rescue=((a[i] > m[i]) & (z[i] > 0)).sum(),
                    early_lost=((a[i] < m[i]) & (won(h, base)[i, sl] > 0)).sum(),
                    switches=(s[i, sl].argmax(1) != base[i, sl].argmax(1)).sum(),
                )
                if k in raw or k == "reader":
                    err = abs(s[i, sl] - assess["s"][i, sl]).max(1)
                    valid = assess["valid"][i, sl]
                    cert = valid & (err < assess["m"][i, sl] / 2)
                    R = (cert & (m[i] == 0)).sum()
                    U = (~cert & (m[i] == 1) & mixed[i]).sum()
                    assert (a[i][cert] == 1).all() and row["rescues"] - row[
                        "harms"
                    ] >= R - U
                    row.update(
                        certified=cert.sum(),
                        R=R,
                        U=U,
                        verified=valid.sum(),
                        mse=assess["before"][i, sl].mean(),
                    )
                if k in raw:
                    tr = audit[i, :3072]
                    te = audit[i, 3072:][sl]
                    target, mag, dot, dist = heads[k][i, sl].T
                    row.update(
                        train_win=tr[:, 1].mean(),
                        train_original=tr[:, 0].mean(),
                        train_fidelity=(tr[:, 2] <= 0.001).mean(),
                        fidelity=(te[:, 2] <= 0.001).mean(),
                        mse=v["pred_err" if primary else "error"][i, sl].mean(),
                        effect=v["effect"][i].mean() if dom == "paired" else None,
                        cosine=(
                            dot.sum() / np.sqrt(target.sum() * mag.sum())
                            if mag.sum() > 0
                            else None
                        ),
                        teacher_error_ratio=dist.sum() / target.sum(),
                        relative_norm=np.sqrt(mag.sum() / target.sum()),
                    )
                    if k in raw:
                        row.update(
                            duplicate_switches=(
                                assess[k + "_duplicate"][i, sl].argmax(-1)
                                != s[i, sl].argmax(-1)
                            ).sum(),
                            rms_shift=(
                                v["dependence"][i, sl].mean() if primary else None
                            ),
                            max_mean_drift=v["drift"][i] if primary else None,
                        )
                logs.append(row)
    for dom, sl in [("native", slice(0, 256)), ("paired", slice(256, None))]:
        for case, cond in [
            ("rescue", wins["paired"] > wins["reader"]),
            ("harm", wins["paired"] < wins["reader"]),
        ]:
            idx = np.flatnonzero(cond[0, sl])
            if not len(idx):
                continue
            r = idx[0] + sl.start
            for key in ["reader", "teacher", "center", "paired", "paired_off"]:
                for a in range(8):
                    examples.append(
                        dict(
                            domain=dom,
                            case=case,
                            method=key,
                            slot=r,
                            action=a,
                            win=y[0, r, a],
                            score=scores[key][0, r, a],
                        )
                    )
    write("fits", logs)
    write("paired_deltas", tests)
    write("gradient", diag)
    write("reversals", reverse)
    write("examples", examples)
    write(
        "synthetic",
        pd.concat([pd.read_csv(p) for p in sorted(W.glob("synthetic*.csv"))]),
    )
    secs = []
    for file in sorted((W / "logs").glob("students[0-9]")):
        for line in file.read_text().splitlines():
            fields = line.split()
            if len(fields) == 4 and fields[0].isdigit():
                secs.append(
                    dict(
                        seed=3072 + int(fields[0]),
                        method=("legacy_" if fields[1] in corrected else "")
                        + fields[1],
                        seconds=float(fields[2]),
                    )
                )
    assert len(secs) == 30
    for k in corrected:
        for i, x in enumerate(raw[k]["elapsed"]):
            secs.append(dict(seed=3072 + i, method=k, seconds=x))
    write("runtime", secs)


if __name__ == "__main__":
    students()
