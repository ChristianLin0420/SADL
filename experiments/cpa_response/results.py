"""Predeclared comparison. Splits are root-disjoint. No test-tuned selection."""

import numpy as np, pandas as pd, os, json
from scipy.stats import binomtest, rankdata, beta
from pathlib import Path

B = Path(os.environ["B"])
O = Path(os.environ["O"])
O.mkdir(exist_ok=True, parents=True)
methods = ["host", "B", "C", "D", "E", "G"]
thresholds = [0, 0.025, 0.05, 0.1, 0.2, 0.4]


def stack(pattern):
    x = sorted(B.glob(pattern))
    assert len(x) == 3, pattern
    return pd.concat([pd.read_csv(p) for p in x], ignore_index=True)


def latent():
    m = stack("metric*.csv.gz")
    assert np.isfinite(m.err).all()
    for ids, suffix in [([], ""), (["fit"], "_fit"), (["contact"], "_contact")]:
        keys = ["group", "method", "kind", "axis", "horizon"] + ids
        a = m.groupby(keys)[["err", "energy", "sign", "valid"]].sum()
        a["r2"] = 1 - a.err / a.energy.where(a.energy > 1e-9)
        a["sign_acc"] = a.sign / a.valid.where(a.valid > 0)
        a["mse"] = m.groupby(keys).err.mean()
        a["n"] = m.groupby(keys).size()
        a.reset_index().to_csv(O / f"effects{suffix}.csv", index=False)
    m[["method", "fit", "alpha"]].drop_duplicates().to_csv(O / "scale.csv", index=False)
    d = stack("dyn*.csv")
    d.to_csv(O / "dynamics.csv", index=False)
    stack("jac*.csv").to_csv(O / "jacobian.csv", index=False)
    print(
        d.query("step==100 and layer.str.startswith('free')")
        .groupby("layer")[["action_r2", "cross_r2"]]
        .mean()
    )
    a = pd.read_csv(O / "effects.csv")
    print(
        a.query(
            'horizon==5 and ((group=="object" and kind=="interaction" and axis=="latent") or (group=="natural" and kind=="action"))'
        ).pivot(index="method", columns=["group", "axis"], values="r2")
    )
    print(
        a.query(
            'horizon==5 and group=="object" and kind=="interaction" and axis=="latent"'
        )[["method", "mse"]]
    )


def curve(q, y):
    ece = 0
    v = []
    for i in range(10):
        ix = np.minimum((q * 10).astype(int), 9) == i
        if ix.any():
            err = abs(q[ix].mean() - y[ix].mean())
            ece += err * ix.mean()
            v.append([i, ix.sum(), q[ix].mean(), y[ix].mean()])
    return ece, v


def decide():
    # Rank from forecasts first. Calibration labels only at threshold selection.
    def hit(ids):
        return np.stack([np.load(B / f"f{i}.npz")["hit"] for i in ids]) > 0

    cal = hit(range(256, 448))
    host = np.load(B / "scorehost.npz")["idx"]
    assert len(host) == 1024
    choices = {"A": host}
    allq = {}
    data = []
    chosen = {}
    arms = {}
    selections = []
    for name in methods:
        score = np.load(B / f"score{name}.npz")
        assert np.array_equal(host, score["idx"])
        q = score["prob"]
        z = q.mean(0)
        allq[name] = z
        gap = q - q[:, np.arange(1024), host][:, :, None]
        conservative = gap.mean(0) - gap.std(0, ddof=1)
        pick = conservative.argmax(1)
        gain = conservative.max(1)
        choices["distance_" + name] = score["cost"].argmin(1)
        choices["mean_" + name] = z.argmax(1)
        opts = []
        for t in thresholds:
            choice = np.where(gain > t, pick, host)
            ch = choice[256:448]
            h = host[256:448]
            delta = cal[np.arange(len(h)), ch].astype(int) - cal[
                np.arange(len(h)), h
            ].astype(int)
            lower = delta.mean() - np.sqrt(2 * np.log(36 / 0.05) / len(h))
            opts.append((delta.sum(), t, choice, lower))
            data.append(
                [
                    name,
                    t,
                    int((ch != h).sum()),
                    int((delta > 0).sum()),
                    int((delta < 0).sum()),
                    lower,
                ]
            )
            arms[name, t] = choice
        gain, t, choice, lower = max(opts, key=lambda r: (r[0], r[1]))
        chosen[name] = max(0, gain)
        selections.append([name, gain, t, lower])
        choices["selected_" + name] = choice if gain > 0 else host
        choices["certified_" + name] = choice if lower > 0 else host
    control = max([m for m in methods if m != "E"], key=lambda m: chosen[m])
    pd.DataFrame(
        data, columns="model threshold changes wins losses lower".split()
    ).to_csv(O / "calibration.csv", index=False)
    pd.DataFrame(selections, columns="model raw_gain threshold lower".split()).to_csv(
        O / "thresholds.csv", index=False
    )
    # First access to test outcomes for the policy comparison.
    y = hit(range(256))
    ix = np.arange(256)
    h = host[:256]
    base = y[ix, h].astype(int)
    rows = []
    decisions = []
    curves = []
    reliability = []
    rank = []
    interval = []
    for method, a in choices.items():
        pick = a[:256]
        success = y[ix, pick].astype(int)
        delta = success - base
        for mask, seed in [(ix >= 0, "all")] + [
            (ix % 3 == j, str(9501 + j)) for j in range(3)
        ]:
            v = delta[mask]
            w = int((v == 1).sum())
            l = int((v == -1).sum())
            rows.append(
                [
                    method,
                    seed,
                    len(v),
                    success[mask].sum(),
                    w,
                    l,
                    v.mean(),
                    (pick[mask] != h[mask]).sum(),
                    binomtest(w, w + l).pvalue if w + l else 1,
                ]
            )
        decisions.extend(
            zip(
                ix,
                ix % 3 + 9501,
                [method] * 256,
                h,
                pick,
                base,
                success,
                y.any(1).astype(int),
            )
        )
    for name, q0 in allq.items():
        q = q0[:256]
        ece, v = curve(q, y)
        reliability.extend([[name, *r] for r in v])
        ranks = rankdata(q, axis=1)
        pos = y.sum(1)
        valid = (pos > 0) & (pos < 16)
        auc = (
            ((ranks * y).sum(1) - pos * (pos + 1) / 2)[valid]
            / (pos * (16 - pos))[valid]
        ).mean()
        for t in thresholds:
            a = arms[name, t][:256]
            v = y[ix, a].astype(int) - base
            curves.append(
                [name, t, (a != h).mean(), (v > 0).sum(), (v < 0).sum(), v.mean()]
            )
        for size in [2, 4, 8, 16]:
            perm = np.argsort(
                (ix[:, None] * 0 + np.arange(16) - h[:, None]) % 16, axis=1
            )[:, :size]
            pick = perm[ix, q[ix[:, None], perm].argmax(1)]
            rank.append(
                [
                    name,
                    size,
                    np.square(q - y).mean(),
                    ece,
                    auc,
                    y[ix, pick].mean(),
                    y[ix[:, None], perm].any(1).mean() - y[ix, pick].mean(),
                ]
            )
    rng = np.random.default_rng(102400)
    for m, r in [
        ("selected_E", "A"),
        ("selected_E", "selected_" + control),
        ("mean_E", "A"),
        ("distance_E", "A"),
        ("mean_E", "mean_host"),
    ]:
        d = y[ix, choices[m][:256]].astype(int) - y[ix, choices[r][:256]].astype(int)
        draws = np.concatenate(
            [rng.choice(d[j::3], size=(10000, len(d[j::3]))) for j in range(3)], axis=1
        ).mean(1)
        interval.append(
            [
                m,
                r,
                d.mean(),
                *np.quantile(draws, [0.025, 0.975]),
                d.mean() - np.sqrt(2 * np.log(2 / 0.05) / len(d)),
            ]
        )
    for k, a, labels in [
        ("summary", rows, "method seed n successes wins losses delta changes sign_p"),
        (
            "decisions",
            decisions,
            "root seed method host choice original success oracle",
        ),
        ("coverage", curves, "model threshold coverage wins losses delta"),
        ("ranking", rank, "model size brier ece auc success regret"),
        ("reliability", reliability, "model bin n prob observed"),
        ("intervals", interval, "method reference delta lo hi conservative_lower"),
    ]:
        pd.DataFrame(a, columns=labels.split()).to_csv(O / f"{k}.csv", index=False)
    print("oracle", y.any(1).sum(), "control", control, selections)
    print(pd.read_csv(O / "summary.csv").query("seed=='all'").to_string(index=False))


if __name__ == "__main__":
    latent()
    decide()
