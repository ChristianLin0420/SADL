"""Consistency checks, paired uncertainty and physical attribution."""

from results import *


def readlog(pattern):
    return pd.concat(
        [pd.read_csv(a) for a in sorted(B.glob(pattern))], ignore_index=True
    )


def verify():
    x = pd.read_csv(O / "decisions.csv")
    s = readlog("single*.csv")
    a = x.merge(s, on=["root", "choice"], validate="many_to_one")
    assert (
        a.groupby("method")
        .size()
        .loc[["A", "distance_E", "mean_host", "mean_E", "selected_E", "selected_C"]]
        .min()
        == 256
    )
    table = []
    for name, t in a.groupby("method"):
        if len(t) != 256:
            continue
        table.append(
            [name, int((t.hit > 0).sum()), int(((t.hit > 0) != t.success).sum())]
        )
    print("batch1", table)
    pd.DataFrame(table, columns=["method", "success", "flips"]).to_csv(
        O / "single.csv", index=False
    )
    v = x.pivot(index="root", columns="method", values="success")
    rng = np.random.default_rng(121577)
    rows = []
    for m in ["D", "E"]:
        for label in ["A", "distance_host", "distance_B", "distance_C", "distance_G"]:
            dif = (v["distance_" + m] - v[label]).to_numpy()
            sample = np.concatenate(
                [rng.choice(dif[k::3], (10000, len(dif[k::3]))) for k in range(3)], 1
            ).mean(1)
            rows.append(
                [
                    m,
                    label,
                    sum(dif > 0),
                    sum(dif < 0),
                    dif.mean(),
                    *np.quantile(sample, [0.025, 0.975]),
                ]
            )
    table = pd.DataFrame(
        rows, columns="method reference wins losses delta lo hi".split()
    )
    print(table)
    table.to_csv(O / "secondary.csv", index=False)
    c = readlog("cost*.gz")
    matches = []
    natural = []
    fallback = []
    episodes = []
    for i in range(1024):
        with np.load(B / f"n{i}.npz") as n, np.load(B / f"f{i}.npz") as f:
            assert int(n["i"]) == i
            u = n["cmd"]
            k = int(n["idx"])
            first = n["hit"]
            hit = f["hit"]
            assert np.unique(u[:, :5].reshape(16, -1), axis=0).shape[0] == 16
            assert (u[:, 5:] == u[0, 5:]).all() and np.array_equal(
                hit[first > 0], first[first > 0]
            )
            assert np.all((hit == 0) | ((hit > 0) & (hit <= 50)))
            mean = n["mu"][0, -1].reshape(25, 2)
            np.testing.assert_allclose(mean * n["std"] + n["mean"], u[k], atol=1e-6)
            if abs(u[k, :5]).max() > 1:
                fallback.append([i, abs(u[k, :5]).max()])
            natural.append(
                [
                    i,
                    int(n["ep"]),
                    int(n["k"]),
                    k,
                    first[k],
                    hit[k],
                    sum(first > 0),
                    sum(hit > 0),
                    abs(u[k, :5]).max(),
                ]
            )
            episodes.append(int(n["ep"]))
            if i < 256:
                for r in x[x.root == i].itertuples():
                    assert r.host == k and int(hit[r.choice] > 0) == r.success
                    matches.append(
                        [
                            i,
                            r.method,
                            first[r.choice],
                            hit[r.choice],
                            n["contact"][r.choice].sum(),
                        ]
                    )
    assert len(set(episodes)) == 1024
    print("outside", fallback)
    nat = pd.DataFrame(
        natural,
        columns="root episode frame index initial hit n25 n50 max_prefix".split(),
    )
    nat.to_csv(O / "natural.csv", index=False)
    print("second solves", 16384 - nat.n25.sum())
    matched = pd.DataFrame(matches, columns="root method first hit contacts".split())
    matched.to_csv(O / "hits.csv", index=False)
    print(
        matched.assign(at25=matched["first"] > 0, at50=matched.hit > 0)
        .groupby("method")[["at25", "at50"]]
        .sum()
    )
    err = []
    y = np.stack([np.load(B / f"f{i}.npz")["hit"] > 0 for i in range(256)])
    for m, u in c.groupby("method"):
        u = u.sort_values(["root", "action"])
        cost = u.cost.to_numpy().reshape(256, 16)
        h = u.hindsight.to_numpy().reshape(256, 16)
        hits = y[np.arange(256), h.argmin(1)]

        def rms(v):
            t = np.asarray(v).reshape(256, 16)
            return np.sqrt(np.square(t - t.mean(1, keepdims=True)).mean())

        err.append(
            [
                m,
                rms(u.signed),
                rms(u.energy),
                rms(cost - h),
                np.mean(h.argmin(1) == cost.argmin(1)),
                hits.sum(),
            ]
        )
    er = pd.DataFrame(
        err,
        columns="method signed_rms energy_rms combined_rms agreement hindsight".split(),
    )
    print(er)
    er.to_csv(O / "cost.csv", index=False)
    rows = []
    for i in range(1536):
        with np.load(B / f"p{i}.npz") as a:
            x = a["x"]
            states = a["state"]
            assert int(a["i"]) == i
            if i < 1024:
                assert np.array_equal(x[0, :2], x[1, :2]) and not np.array_equal(
                    x[0, 2:5], x[1, 2:5]
                )
            elif i < 1280:
                assert np.array_equal(x[0, 2:], x[1, 2:]) and not np.array_equal(
                    x[0, :2], x[1, :2]
                )
            else:
                assert np.array_equal(states[:16], states[16:]) and not np.array_equal(
                    *a["init"]
                )
            assert np.unique(a["cmd"].reshape(16, -1), axis=0).shape[0] == 16
            rows.append(
                [
                    i,
                    int(a["key"]),
                    int(a["retry"]),
                    np.mean(a["contact"].any(1)),
                    sum(a["hit"] > 0),
                ]
            )
    assert len(set(r[1] for r in rows)) == 1536
    pd.DataFrame(
        rows, columns="root key rejected contact_rate hit_count".split()
    ).to_csv(O / "pairs.csv", index=False)
    print("all scene checks passed")


def repeat():
    t = readlog("repeat*.csv")
    assert len(t) == 256 * 7 * 4
    v = t.pivot(index=["root", "draw"], columns="method", values="hit") > 0
    print("success by draw", v.groupby("draw").sum())
    q = t[t.draw == 0].merge(
        readlog("single*.csv").rename(columns={"choice": "action"}),
        on=["root", "action"],
        suffixes=("_repeat", "_single"),
    )
    assert len(q[q.method.isin(["A", "host", "E"])]) == 3 * 256
    assert (q.hit_repeat == q.hit_single).all()
    rng = np.random.default_rng(1221)
    data = []
    for m in "BCDEG":
        for b in ["A", "B", "C", "G"]:
            if m == b:
                continue
            d = (v[m].astype(float) - v[b].astype(float)).groupby("root").mean().values
            S = np.concatenate(
                [rng.choice(d[j::3], (10000, len(d[j::3]))) for j in range(3)], 1
            ).mean(1)
            data.append(
                [
                    m,
                    b,
                    d.mean(),
                    *np.quantile(S, [0.025, 0.975]),
                    sum(d > 0),
                    sum(d < 0),
                ]
            )
    report = pd.DataFrame(
        data, columns="method reference delta lo hi positive negative".split()
    )
    print(report[report.method.isin(["D", "E"])])
    report.to_csv(O / "stability.csv", index=False)
    v.groupby("draw").sum().to_csv(O / "replicates.csv")
    t.to_csv(O / "draws.csv", index=False)


if __name__ == "__main__":
    verify()
    if len(list(B.glob("repeat*.csv"))) == 6:
        repeat()
