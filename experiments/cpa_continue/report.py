"""Offline audit. All scores use held-out roots or explicit substitutions."""

from pathlib import Path
import numpy as np, pandas as pd, sys, hashlib, itertools, json, shutil

T = Path(sys.argv[1])
H = Path("docs/mh_peira/conditional/continuation")


def write(name, data):
    pd.DataFrame(data).to_csv(H / (name + ".csv"), index=False, float_format="%.10g")


manifest = (T / "manifest.sha256").read_text().splitlines()
for line in manifest:
    sha, name = line.split("  ", 1)
    assert hashlib.sha256((T / name).read_bytes()).hexdigest() == sha, name
for status in (T / "logs").glob("*.status"):
    assert status.read_text().strip() == "0"
print(len(manifest), "archive files verified")
shutil.copyfile(T / "manifest.sha256", H / "manifest.sha256")
for name in ["path", "synth"]:
    d = pd.concat([pd.read_csv(T / f"{name}{i}.csv") for i in range(4)])
    assert np.isfinite(d.select_dtypes("number")).all().all()
    write(name, d)
# Branch checks
panels = []
spectra = []
for k, domain in enumerate(["native", "paired"]):
    ds = [dict(np.load(T / f"pilot/{k}_{b:03d}.npz")) for b in range(16 * (k + 1))]
    h = np.concatenate([d["h"] for d in ds])
    ref = np.concatenate([d["ref"] for d in ds])
    assert np.array_equal(h[:, :, :2].any(2), ref.any(2))
    print(domain, "prefix slots", h.shape[0] * h.shape[1])
    if k:
        q = h.reshape(-1, 2, 16, 6)
        y = np.maximum(q[:, :, :, :1], q[:, :, :, 1:]) > 0
        for i in range(5):
            masks = y[:, :, :, i]
            gap = masks.any(2).all(1) & ~masks.all(1).any(1)
            reverse = (masks[:, 0] & ~masks[:, 1]).any(1) & (
                masks[:, 1] & ~masks[:, 0]
            ).any(1)
            spectra.append(
                dict(
                    controller=i,
                    disjoint=gap.sum(),
                    strict_reversal=reverse.sum(),
                    shared_win=masks.all(1).any(1).sum(),
                )
            )
        h = np.stack([h[::2, :8], h[1::2, 8:]], 1).reshape(-1, 8, 6)
    y = np.maximum(h[:, :, :1], h[:, :, 1:]) > 0
    for i in range(5):
        v = y[:, :, i]
        panels.append(
            dict(
                domain=domain,
                controller=i,
                rows=len(y),
                uniform=v.mean(),
                disagreement=(v != y[:, :, 0]).mean(),
                oracle=v.any(1).mean(),
                release=v[:, 0].mean(),
                changed=np.ptp(y.astype(int), 2).any(1).sum(),
                disjoint=(y.any(1).all(1) & ~y.all(2).any(1)).sum(),
                forced_change=(
                    v.any(1) & y[:, :, 0].any(1) & ~(v & y[:, :, 0]).any(1)
                ).sum(),
            )
        )
write("pilot", panels)
write("physical", spectra)


def ctr(x):
    return x - x.mean(1, keepdims=True)


def fdata(tag, seed, cv):
    ds = [
        dict(np.load(T / f"out/{tag}{seed*6+b:02d}.npz"))
        for b in (range(5) if cv else [5])
    ]
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


stats = []
examples = []
contrasts = []
for cv in [True, False]:
    split = "crossfit" if cv else "validation"
    for k, domain in enumerate(["native", "paired"]):
        delta = {}
        for j in range(3):
            d = fdata("t", j, cv)
            mask = (d["te"] >= 1280) == k
            d = {key: x[mask] for key, x in d.items()}
            y = d["y"]
            h = d["h"]

            def choice(s):
                return y[np.arange(len(y)), s.argmax(1)]

            assert np.allclose(
                d["frozen_raw"], fdata("s", j, cv)["base"][mask, :, 0], atol=1e-4
            )
            for key in ["frozen", "mse", "effects", "shuffle"]:
                m, e, c = d[key + "_stats"].mean(0)
                for how in ["raw", "factor", "dist"]:
                    score = d[key + "_" + how]
                    a = choice(score)
                    b = choice(d["frozen_" + how])
                    mixed = np.ptp(y, axis=1) > 0
                    late = mixed & (h.max(1) == 0)
                    pair = y[:, :, None] > y[:, None, :]
                    good = score[:, :, None] > score[:, None, :]
                    stats.append(
                        dict(
                            split=split,
                            domain=domain,
                            method=key,
                            reader=how,
                            seed=3072 + j,
                            error=m,
                            effect_error=e,
                            cosine=c,
                            success=a.mean(),
                            late=a[late].mean(),
                            ordered=good[pair].mean(),
                            rescues=((a - b) > 0).sum(),
                            harm=((a - b) < 0).sum(),
                            vs_release=(a - y[:, 0]).mean(),
                        )
                    )
                    delta.setdefault((key, how), []).append(a - b)
                    if not cv and key == "effects" and j == 0:
                        for sign in [-1, 1]:
                            r = np.where(a - b == sign)[0]
                            if len(r):
                                ix = r[0]
                                examples.append(
                                    dict(
                                        reader=how,
                                        domain=domain,
                                        row=d["te"][ix],
                                        change=sign,
                                        before=d["frozen_" + how][ix].argmax(),
                                        after=score[ix].argmax(),
                                        outcomes="".join(map(str, y[ix].astype(int))),
                                    )
                                )
        for (key, how), v in delta.items():
            v = np.array(v).reshape(3, -1, k + 1).mean(2)
            rng = np.random.default_rng(433)
            sims = np.concatenate(
                [
                    v[
                        rng.integers(3, size=(250, 3, 1)),
                        rng.integers(v.shape[1], size=(250, 1, v.shape[1])),
                    ].mean((1, 2))
                    for _ in range(20)
                ]
            )
            lo, hi = np.quantile(sims, [0.025, 0.975])
            contrasts.append(
                dict(
                    split=split,
                    domain=domain,
                    method=key,
                    reader=how,
                    delta=v.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
write("transition", stats)
write("switches", examples)
write("contrasts", contrasts)
