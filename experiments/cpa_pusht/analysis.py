"""Read-only decision replay from saved scores. Crossed paired bootstrap."""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from scipy.stats import rankdata

D = Path("docs/mh_peira/conditional/pusht/evidence")
METHODS = ["A", "E", "H1", "spectral", "CPA"]
SEEDS = range(4200, 4210)
labels = [
    "native",
    "constant",
    "switch",
    "direct",
    "cap_constant",
    "cap_switch",
    "cap_direct",
]


def choose(cost, travel, base, cap):
    ok = np.ones_like(cost, dtype=bool)
    if cap:
        ok = travel <= travel[np.arange(len(base)), base, None]
    return np.argmin(np.where(ok, cost, np.inf), axis=1), ok


def read(f):
    return json.loads(f.read_text())


def load():
    outcomes = pd.read_csv(D / "outcomes.csv.gz").sort_values(["task", "candidate"])
    assert (
        len(outcomes) == 256 * 33
        and not outcomes.duplicated(["task", "candidate"]).any()
    )
    return {k: v.to_numpy().reshape(-1, 33) for k, v in outcomes.items()}


def summary():
    o = load()
    ix = np.arange(256)
    flat = []
    learning = []
    measures = []
    routes = []
    mask = []
    heads = []
    for s in SEEDS:
        ref = np.load(D / f"ref_{s}.npz")
        base = ref["native"][:, :32].argmin(1)
        for method in METHODS:
            tag = f"{s}_{method}"
            audit = read(D / f"audit_{tag}.json")
            route = pd.read_csv(D / f"route_{tag}.csv")
            routes.append(route)
            for name, v in route.groupby("factor"):
                for k in ["slope", "error", "flat", "cross", "spread"]:
                    audit[name + "_" + k] = v[k].mean()
            measures.append(dict(method=method, seed=s, **audit))
            a = np.load(D / f"scores_{tag}.npz")
            if method == "A":
                assert np.array_equal(a["native"], ref["native"])
            if method not in ("A", "E"):
                r = read(D / (tag + ".json"))
                r.pop("mask")
                mask.append(r)
                t = pd.read_csv(D / (tag + ".csv"))
                learning.append(t)
            for head in labels:
                k = head.removeprefix("cap_")
                cost = a[k]
                assert cost.shape == (256, 33) and np.isfinite(cost).all()
                selected, ok = choose(
                    cost[:, :32], ref["move"][:, :32], base, head.startswith("cap_")
                )
                actual = lambda key: o[key][ix, selected]
                x = {
                    k: actual(k)
                    for k in "success ever agent block angle net path contact block_hit".split()
                }
                y = o["block"][:, :32]
                sc = cost[:, :32]
                c = rankdata(sc, axis=1)
                b = rankdata(y, axis=1)
                c -= c.mean(1, keepdims=True)
                b -= b.mean(1, keepdims=True)
                corr = (c * b).sum(1) / np.maximum(
                    1.0e-8, np.linalg.norm(c, axis=1) * np.linalg.norm(b, axis=1)
                )
                ep_cost = cost[:, 32]
                expert_win = (cost[:, :32] > ep_cost[:, None]).mean(1)
                task_delta = x["block"] - o["block"][ix, base]
                flat.append(
                    pd.DataFrame(
                        dict(
                            **x,
                            seed=s,
                            task=ix,
                            episode=o["episode"][:, 0],
                            method=method,
                            head=head,
                            choice=selected,
                            baseline=base,
                            changed=selected != base,
                            helped=task_delta < -1,
                            hurt=task_delta > 1,
                            travel_increase=x["net"] > o["net"][ix, base] + 1.0e-7,
                            gate=a["primary_gate"],
                            target=o["startblock"][:, 0],
                            available=o["success"][:, :32].max(1),
                            regret=x["block"] - y.min(1),
                            eligible=ok.sum(1),
                            possible=np.where(ok, o["success"][:, :32], 0).max(1),
                            travel_proxy=ref["move"][ix, selected],
                            rank_corr=corr,
                            expert_win=expert_win,
                            expert_first=cost.argmin(1) == 32,
                        )
                    )
                )
    df = pd.concat(flat, ignore_index=True)
    df.to_csv(D / "decisions.csv.gz", index=False)
    cols = "success ever block_hit block regret angle agent net path changed helped hurt eligible possible travel_increase rank_corr expert_win expert_first".split()
    e = df.groupby(["method", "head", "seed"])[cols].mean()
    e.to_csv(D / "per_seed.csv")
    e.groupby(level=[0, 1]).mean().to_csv(D / "summary.csv")
    df.assign(group=np.where(df.target >= 20, "mobile", "small")).groupby(
        ["group", "method", "head"]
    )[cols].mean().to_csv(D / "by_motion.csv")
    df.groupby(["available", "method", "head"])[cols].mean().to_csv(
        D / "by_coverage.csv"
    )
    metrics = pd.DataFrame(measures)
    metrics.to_csv(D / "representations.csv", index=False)
    pd.concat(routes).to_csv(D / "routes.csv.gz", index=False)
    pd.concat(learning).to_csv(D / "training.csv", index=False)
    pd.DataFrame(mask).to_csv(D / "masks.csv", index=False)
    return df, metrics


def intervals(df, metrics):
    samples = 10000
    rng = np.random.default_rng(635101)
    sw = rng.multinomial(10, np.full(10, 0.1), samples) / 10
    tw = rng.multinomial(256, np.full(256, 1 / 256), samples) / 256
    groups = {
        (m, h): q.sort_values(["seed", "task"])
        for (m, h), q in df.groupby(["method", "head"])
    }
    rows = []
    draws = []

    def paired(contrast, k, values):
        if len(values) == 2560:
            x = values.reshape(10, 256)
            v = ((sw @ x) * tw).sum(1)
        else:
            v = sw @ values
        draws.append(v)
        rows.append(
            dict(contrast=contrast, metric=k, mean=values.mean(), sd=v.std(ddof=1))
        )

    pairs = [
        ("A", "cap_switch", "A", "native"),
        ("A", "switch", "A", "native"),
        ("A", "cap_switch", "A", "cap_constant"),
        ("E", "cap_switch", "E", "native"),
        ("E", "cap_switch", "A", "cap_switch"),
        ("CPA", "cap_switch", "CPA", "native"),
        ("CPA", "cap_switch", "CPA", "cap_constant"),
        ("CPA", "cap_switch", "CPA", "cap_direct"),
    ]
    pairs += [
        ("CPA", h, k, h)
        for k in ["H1", "spectral"]
        for h in ["native", "cap_switch", "switch"]
    ]
    for m, h, r, t in pairs:
        for key in ["regret", "success", "block_hit", "angle", "net", "path"]:
            diff = groups[m, h][key].to_numpy() - groups[r, t][key].to_numpy()
            paired(f"{m}.{h} - {r}.{t}", key, diff)
    for m, r in [("CPA", "H1"), ("CPA", "spectral"), ("CPA", "A"), ("E", "A")]:
        for k in ["pusher", "block", "rotation", "rank", "agent_error", "block_error"]:
            z = metrics.pivot(index="seed", columns="method", values=k)
            paired(m + " - " + r, k, (z[m] - z[r]).values)
    tab = pd.DataFrame(rows)
    se = tab.sd.to_numpy()
    crit = np.quantile(
        np.max(
            np.abs(
                (np.array(draws).T - tab["mean"].to_numpy())
                / np.where(se > 1e-12, se, np.inf)
            ),
            axis=1,
        ),
        0.95,
    )
    tab["lo"] = tab["mean"] - crit * se
    tab["hi"] = tab["mean"] + crit * se
    tab["critical"] = crit
    tab.to_csv(D / "intervals.csv", index=False)


if __name__ == "__main__":
    intervals(*summary())
