from pathlib import Path
import numpy as np, pandas as pd, sys

T = Path(sys.argv[1])
H = Path("docs/mh_peira/conditional/continuation")


def write(k, x):
    pd.DataFrame(x).to_csv(H / f"{k}.csv", index=False, float_format="%.10g")


def c(x):
    return x - x.mean(-1, keepdims=True)


def boot(v, seed=302):
    rng = np.random.default_rng(seed)
    samples = []
    for num, den in v:
        ix = rng.integers(0, len(num), (5000, len(num)))
        samples.append(num[ix].sum(1) / den[ix].sum(1))
    return np.quantile(np.mean(samples, axis=0), [0.05, 0.95])


def data(prefix, level, j, cv):
    ds = [
        dict(np.load(T / f"out/{prefix}{level*18+j*6+b:02d}.npz"))
        for b in (range(5) if cv else [5])
    ]
    order = np.concatenate([d["te"] for d in ds]).argsort()
    return {k: np.concatenate([d[k] for d in ds])[order] for k in ds[0]}


rows = []
effects = []
for prefix, base, keys in [
    (
        "s",
        "base",
        [
            "visual",
            "true",
            "true_hit",
            "base_hit",
            "state",
            "state_hit",
            "code",
            "pixels",
            "cross_base",
            "cross_true",
        ],
    ),
    ("r", "repeat", ["token", "history", "oracle_start"]),
]:
    for level, loss in enumerate(["raw", "centered"]):
        for cv, split in [(True, "crossfit"), (False, "validation")]:
            ds = [data(prefix, level, j, cv) for j in range(3)]
            ix = ds[0]["te"]
            assert np.unique(ix).size == len(ix) == (3072 if cv else 768)
            for key in [base, *keys]:
                deltas = []
                record = dict(loss=loss, split=split, method=key, reference=base)
                for k, domain in enumerate(["native", "paired"]):
                    sl = ix >= 1280 if k else ix < 1280
                    y = ds[0]["y"][sl]
                    h = ds[0]["h"][sl]
                    mixed = np.ptp(y, axis=1) > 0
                    late = mixed & (h.max(1) == 0)
                    diff = []
                    dv = []
                    for j, d in enumerate(ds):
                        assert np.array_equal(d["y"][sl], y)
                        s = d[key][sl, :, 0]
                        score = d[base][sl, :, 0]
                        acc = lambda s: y[np.arange(len(y)), s.argmax(1)]
                        a = acc(s)
                        b = acc(score)
                        err = lambda x: (c(x - y) ** 2).mean(1)
                        diff.append(err(score) - err(s))
                        dv.append(a - b)
                        rows.append(
                            dict(
                                method=key,
                                loss=loss,
                                split=split,
                                domain=domain,
                                seed=3072 + j,
                                n=len(y),
                                mixed=mixed.sum(),
                                late=late.sum(),
                                ref=y[:, 0].mean(),
                                ceiling=y.max(1).mean(),
                                success=a.mean(),
                                error=err(s)[mixed].mean(),
                                late_success=a[late].mean(),
                                early_error=np.square(d[key][sl, :, 1] - h).mean(),
                                gain=((a - b) > 0).sum(),
                                harm=((a - b) < 0).sum(),
                            )
                        )
                    root = lambda x: x.reshape(-1, k + 1).sum(1)
                    deltas.append((root(np.mean(diff, 0) * mixed), root(mixed)))
                    record[domain] = np.mean(dv)
                    record[domain + "_lo"], record[domain + "_hi"] = boot(
                        [(root(np.mean(dv, 0)), root(np.ones(len(y))))]
                    )
                record["reduction"] = np.mean([a.sum() / b.sum() for a, b in deltas])
                record["lo"], record["hi"] = boot(deltas)
                effects.append(record)
write("screen", rows)
write("effects", effects)
print(
    pd.DataFrame(effects)
    .query("loss=='centered'")[
        ["method", "split", "native", "paired", "reduction", "lo"]
    ]
    .round(5)
    .to_string(index=False)
)
