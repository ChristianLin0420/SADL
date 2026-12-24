"""Separate menu results, deterministic game certificates and natural outcomes."""

import os, sys, numpy as np, pandas as pd
from pathlib import Path
from margin import solve

B = Path(os.environ["B"])
O = Path(os.environ["O"])
O.mkdir(exist_ok=True, parents=True)


def gather(j):
    fit = np.load(B / f"fit{j}_0.npz")
    ids = fit["ids"]
    samples = [np.load(B / f"root{i}.npz") for i in dict.fromkeys(ids)]
    cat = lambda k: np.concatenate([p[k] for p in samples])
    host = cat("idx")
    hit = cat("hits") > 0
    g = np.concatenate([a["goal"].repeat(len(a["idx"]), axis=0) for a in samples])
    z = cat("pred")[:, :, -1].astype(float)
    y = cat("actual")
    tr = ids // 6 % 4 != 3
    d = np.square(z - g[:, None]).sum(-1)
    scale = d[tr].std()
    cap = np.square(z[tr] - y[tr]).sum(-1).mean() / scale
    d /= scale
    # Host if successful, then lowest menu index. No witness for all-failure rows.
    r = np.arange(len(ids))
    host_hit = hit[r, host]
    w = np.where(host_hit, host, hit.argmax(1))
    ii, b = np.nonzero(tr[:, None] & hit.any(1)[:, None] & ~hit)
    c = d[ii, b] - d[ii, w[ii]]
    rows = []
    stats = []

    def output(name, score=None):
        pick = host if score is None else score.argmin(1)
        val = hit[r, pick]
        for l, i in enumerate(ids):
            win = hit[l]
            worst = np.nan
            if score is not None and win.any() and not win.all():
                worst = score[l, ~win].min() - score[l, w[l]]
            rows.append(
                dict(
                    root=i,
                    pose=int(l > 0 and ids[l - 1] == i),
                    seed=j + 9501,
                    train=tr[l],
                    source="natural" if i < 256 else "paired",
                    method=name,
                    host=host[l],
                    choice=pick[l],
                    success=int(val[l]),
                    first=int(host_hit[l]),
                    oracle=int(win.any()),
                    margin=worst,
                )
            )

    output("host")
    output("rescore", d)
    output("observed_endpoint", np.square(y - g[:, None]).sum(-1))
    output("shuffled_goal", np.square(z - np.roll(g, 2, axis=0)[:, None]).sum(-1))

    def metric(name, v, e):
        err = e[tr].reshape(-1, 32)
        M, p, info = solve(c, v[ii, b], v[ii, w[ii]], err, cap, True)
        np.savez(
            O / f"witness{j}_{name}.npz",
            M=M,
            p=p,
            c=c,
            rows=ids[ii],
            bad=b,
            good=w[ii],
            diff1=v[ii, b],
            diff2=v[ii, w[ii]],
            cov=err.T @ err / len(err),
        )
        info.update(seed=j + 9501, variant=name, cap=cap)
        stats.append(info)
        output(name, d + (v @ M * v).sum(-1))
        output(name + "_iso", d + np.square(v).sum(-1) * info["tau"] / 64)

    # Existing predicted codes as metric-only baseline.
    train = y[tr].reshape(-1, 192)
    val, U = np.linalg.eigh(np.cov(train.T))
    V = U[:, -32:] / np.sqrt(val[-32:] + 0.01 * val.mean())
    metric("existing", (z - g[:, None]) @ V, (z - y) @ V)
    for k, name in enumerate(["restricted", "extended", "block6"]):
        a = np.load(B / f"fit{j}_{k}.npz")
        assert np.array_equal(a["ids"], ids)
        for arm in a.files[3:]:
            v = a[arm] - a["goal"][:, None]
            e = a[arm] - a["target"]
            if arm == "mse":
                metric(name, v, e)
            else:
                cost = np.square(v).sum(-1)
                output(
                    name + "_" + arm,
                    d + cost * (0.1 * cap / np.square(e[tr]).sum(-1).mean()),
                )
                if arm in ["ordinal", "margin"]:
                    output(name + "_" + arm + "_alone", cost)
    pd.DataFrame(stats).to_csv(O / f"game{j}.csv", index=False)
    pd.DataFrame(rows).to_csv(O / f"choices{j}.csv", index=False)
    print(pd.DataFrame(stats)[["seed", "variant", "lower", "upper", "error_ratio"]])


if __name__ == "__main__":
    gather(int(sys.argv[1]))
