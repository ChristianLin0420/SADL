"""Development estimates. The training seed, rather than a diagnostic frame, is replicated."""

import numpy as np, pandas as pd, json, itertools
from .math_check import O


def read(path):
    return json.loads(path.read_text())


def save(x, name):
    x.to_csv(O / (name + ".csv"), index=False, float_format="%.10g")


def interval(x, paired=True):
    x = np.asarray(x)
    rng = np.random.default_rng(7544)
    n = len(x)
    b = rng.choice(n, (10000, n))
    if x.ndim == 1:
        mu = x[b].mean(1)
    else:
        j = rng.choice(x.shape[1], (10000, x.shape[1]))
        mu = x[b[:, :, None], j[:, None, :]].mean((1, 2))
    return [x.mean(), *np.quantile(mu, [0.025, 0.975])]


def synthetic():
    syn = pd.concat([pd.read_csv(O / f"synthetic{i}.csv") for i in range(2)])
    assert (
        len(syn.drop_duplicates(["case", "method", "rate", "k", "seed"])) == 3600
        and not syn.isna().any().any()
    )
    for v in ["object", "arm", "cpa", "regret"]:
        syn["change_" + v] = syn[v] - syn["prior_" + v]
    syn["positive"] = syn["dot"] > 1.0e-8
    syn["improved"] = syn["drop"] > 1.0e-8
    save(
        syn.groupby(["rate", "k", "case", "method"])
        .mean(numeric_only=True)
        .reset_index(),
        "synthetic_summary",
    )
    rows = []
    for (case, method), df in syn.groupby(["case", "method"]):
        a = df.groupby("seed").mean(numeric_only=True)
        h = (
            syn.query('case==@case and method=="H1"')
            .groupby("seed")
            .mean(numeric_only=True)
        )
        for v in ["object", "arm", "cpa", "regret"]:
            rows.append([case, method, v, a[v].mean(), *interval(a[v] - h[v])])
    save(
        pd.DataFrame(rows, columns="case method metric level vsH1 lo hi".split()),
        "synthetic_paired",
    )
    print(
        syn.query('case=="lost"')
        .groupby("method")[
            ["object", "arm", "regret", "change_cpa", "positive", "improved"]
        ]
        .mean()
        .round(4)
    )
    print(
        syn.query('method=="project"')
        .groupby(["rate", "case"])[
            ["contact", "object", "regret", "change_cpa", "dot", "drop"]
        ]
        .mean()
        .round(5)
    )


def branch():
    S = range(7540, 7544)
    keys = ["".join(t) for t in itertools.product("01", repeat=3)]
    rows = []
    pulse = []
    paths = {}
    for s in S:
        a = read(O / f"{s}_acq0.json")
        assert a == read(O / f"{s}_acq1.json")
        for k in ["A"] + keys + ["H"]:
            path = O / f"{s}_{k}.json"
            if not path.exists():
                continue
            m = read(path)
            v = a if k == "A" else m["metrics"]
            if k != "A":
                for j, q in enumerate(read(O / f"{s}_{k}_pulse.json")):
                    pulse.append(
                        dict(
                            s=s,
                            key=k,
                            step=800 + j * 32,
                            **{t: np.mean(vv) for t, vv in q["Z"].items()},
                        )
                    )
            for layer, d in v.items():
                paths[s, k, layer] = d
                rows.append(
                    dict(
                        s=s,
                        key=k,
                        layer=layer,
                        **{t: np.mean(b) for t, b in d.items()},
                        elapsed=m.get("elapsed", m.get("seconds")),
                        peak=m["peak"],
                    )
                )
    df = pd.DataFrame(rows)
    save(df, "branches")
    save(pd.DataFrame(pulse), "pulse")

    def x(k, v="rotation", l="Z"):
        return np.array([paths[s, k, l][v] for s in S])

    tests = []
    for t in ("rotation", "block", "agent"):
        X = lambda k: x(k, t)
        tests.extend(
            [(t, "101-A", X("101") - X("A")), (t, "101-100", X("101") - X("100"))]
        )
        for k in keys[1:]:
            active = [i for i, bit in enumerate(k) if bit == "1"]
            contrast = sum(
                np.prod([1 if i[j] == "1" else -1 for j in active]) * X(i) for i in keys
            ) / (2 ** (3 - len(active)))
            tests.append((t, "factor" + k, contrast))
    eff = pd.DataFrame(
        [[t, k, *interval(v), *v.mean(1)] for t, k, v in tests],
        columns=["metric", "contrast", "mean", "lo", "hi", *S],
    )
    save(eff, "effects")
    print(eff.iloc[:9].round(4))
    qa = pd.DataFrame(
        dict(
            s=S,
            A=x("A").mean(1),
            growth=(x("101") - x("A")).mean(1),
            pusher=(x("101", "agent") - x("A", "agent")).mean(1),
            pressure=(x("101") - x("100")).mean(1),
        )
    )
    qa["qualified"] = (
        (qa.A <= 0.9) & (qa.growth >= 0.10) & (qa.pusher <= 0.05) & (qa.pressure > 0)
    )
    save(qa, "qualification")
    assert qa[qa.qualified].s.tolist() == [7540]
    print(
        df[df.layer == "Z"]
        .groupby("key")[["rotation", "fixed_rotation", "agent", "block"]]
        .mean()
        .round(4)
    )


def signal():
    a = pd.DataFrame(sum([read(O / f"{s}_signal.json") for s in range(7540, 7544)], []))
    assert len(a) == 384
    a["positive"] = a.pred > 0
    a["decrease"] = a.heldout > 0
    a["corr_sign"] = a.positive == a.decrease
    save(a, "signal")
    save(
        a.groupby(["seed", "k", "kind"]).mean(numeric_only=True).reset_index(),
        "signal_summary",
    )
    print(
        a.groupby("kind")[
            [
                "raw2",
                "norm2",
                "same",
                "cross",
                "pred",
                "heldout",
                "decrease",
                "corr_sign",
            ]
        ]
        .mean()
        .to_string()
    )
    print(a.groupby("kind").drift.max())
    for kind in ["fit", "design", "dev"]:
        x = np.load(O / f"{kind}_banks.npz")
        print(kind, x["hits"].mean())
    print(
        "math",
        pd.read_csv(O / "stability.csv")[["ge", "he"]].max(),
        pd.read_csv(O / "fixed.csv").max_error.max(),
    )


if __name__ == "__main__":
    synthetic()
    signal()
    branch()
