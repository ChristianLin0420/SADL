"""Explicit calibration and transfer on a small training-only panel. No policy adapts using evaluation rows."""

from pathlib import Path
import numpy as np, pandas as pd, itertools, sys

T = Path(sys.argv[1])
H = Path("docs/mh_peira/conditional/continuation")
feedback = len(sys.argv) > 2 and sys.argv[2] == "refresh"
folder = "refresh" if feedback else "pilot"
prefix = "fb" if feedback else "lib"


def write(name, data):
    name = ("refresh_" if feedback else "") + name
    pd.DataFrame(data).to_csv(H / (name + ".csv"), index=False, float_format="%.10g")


def c(v):
    return v - v.mean(1, keepdims=True)


def span(v):
    return np.ptp(v, axis=1).mean(0)


def fit(x, y):
    m = x.shape[-1]
    a = x.reshape(-1, m)
    b = y.reshape(len(a), -1)
    return np.linalg.solve(a.T @ a + 0.1 * np.eye(m), a.T @ b)


def roots(a, b):
    return np.r_[a:b, 128 + a * 2 : 128 + b * 2]


train, val, cal = roots(0, 32), roots(32, 64), roots(0, 64)
pairs = ["".join(map(str, ix)) for ix in itertools.combinations(range(4), 2)]
rows = []
selection = []
gaps = []
sv = []
for seed in range(3072, 3078):
    d = dict(np.load(T / f"out/{prefix}{seed}.npz"))
    y = d["y"]
    b = c(d["base"])
    assert np.array_equal(d["te"], np.r_[128:256, 1536:1792])
    # Select from controllers 0 to 3 without consulting the held-out controller.
    top = "".join(sorted(map(str, np.argsort(-y[cal, :, :4].mean((0, 1)))[:2])))
    for residual in [True, False]:
        source = "cond" if residual else "direct"
        off = b if residual else np.zeros_like(b)
        raw = c(y) - off
        X = raw[:, :, :4]
        singular = np.linalg.svd(X[cal].reshape(-1, 4), compute_uv=False)
        sv.append(
            dict(
                seed=seed, method=source, **{f"s{i}": v for i, v in enumerate(singular)}
            )
        )
        crit = {}
        for pair in pairs:
            p = X[:, :, list(map(int, pair))]
            w = fit(p[train], X[train])
            rho = span(X[val] - p[val] @ w)
            kappa = abs(w).sum(0)
            epsilon = max(span(p[val] - (c(d[source + pair]) - off)[val]))
            crit[pair] = max(rho + kappa * epsilon)
            selection.append(
                dict(
                    seed=seed,
                    source=source,
                    pair="p" + pair,
                    criterion=crit[pair],
                    rho=max(rho),
                    kappa=max(kappa),
                    epsilon=epsilon,
                )
            )
        if not residual:
            uncond = min(crit, key=crit.get)
        # Independent fifth policy used here only for a small coefficient fit.
        for pair in pairs + ["00"]:
            p = raw[:, :, list(map(int, pair))]
            w = fit(p[cal], raw[cal, :, 4])
            pred = c(d[source + pair]) - off
            scores = (off + pred @ w)[:, :, 0]
            for domain, ix in [
                ("native", np.arange(64, 128)),
                ("paired", np.arange(256, 384)),
            ]:
                yy = y[ix, :, 4]
                rr = np.arange(len(ix))
                eps = max(span(p[ix] - pred[ix]))
                rho = float(span(raw[ix, :, 4] - (p[ix] @ w)[:, :, 0]))
                loss = yy.max(1) - yy[rr, scores[ix].argmax(1)]
                bound = abs(w).sum() * eps + rho
                assert loss.mean() <= bound + 1e-5
                rows.append(
                    dict(
                        seed=seed,
                        method=source,
                        pair="p" + pair,
                        domain=domain,
                        selected=pair == min(crit, key=crit.get),
                        top=pair == top,
                        success=yy.max(1).mean() - loss.mean(),
                        regret=loss.mean(),
                        oracle=yy.max(1).mean(),
                        release=yy[:, 0].mean(),
                        coarse=yy[rr, b[ix, :, 0].argmax(1)].mean(),
                        rho=rho,
                        eps=eps,
                        kappa=abs(w).sum(),
                        bound=bound,
                    )
                )
write("transfer", rows)
write("selection", selection)
write("spectrum", sv)
df = pd.DataFrame(rows)
agg = []
for (s, domain), v in df.groupby(["seed", "domain"]):
    uncond = v.query("method=='direct' and selected").pair.iloc[0]
    for name, group in v.groupby("method"):
        for strategy, m in [
            ("selected", group.selected),
            ("random_mean", group.pair != "p00"),
            ("duplicate", group.pair == "p00"),
            ("return", group.top),
            ("unconditional", group.pair == uncond),
        ]:
            r = group[m]
            agg.append(
                dict(
                    seed=s,
                    domain=domain,
                    method=name,
                    rule=strategy,
                    **r[["success", "oracle", "release", "coarse", "bound", "regret"]]
                    .mean()
                    .to_dict(),
                )
            )
write("policy", agg)
print(
    pd.DataFrame(agg)
    .groupby(["domain", "method", "rule"])
    .success.mean()
    .unstack()
    .round(4)
)
for k in range(2):
    h = np.concatenate(
        [np.load(T / f"{folder}/{k}_{b:03d}.npz")["h"] for b in range(16 * (1 + k))]
    )
    if feedback:
        for idx in range(16 * (1 + k)):
            with np.load(T / f"pilot/{k}_{idx:03d}.npz") as orig, np.load(
                T / f"refresh/{k}_{idx:03d}.npz"
            ) as new:
                assert np.array_equal(
                    orig["h"][:, :, :2], new["h"][:, :, :2]
                ) and np.array_equal(orig["st"], new["st"])
    if k:
        h = np.stack([h[::2, :8], h[1::2, 8:]], 1).reshape(-1, 8, 6)
    y = (np.maximum(h[:, :, :1], h[:, :, 1:]) > 0).astype(float)
    gap = y.max(1).mean(1) - y.mean(2).max(1)
    for i in range(len(y)):
        gaps.append(
            dict(
                domain=["native", "paired"][k],
                row=i,
                gap=gap[i],
                feasible=y[i].max(0).sum(),
                best_common=y[i].sum(1).max(),
            )
        )
    print(k, np.round(gap.mean(), 6), (gap > 1e-8).sum())
write("continuation_value", gaps)
