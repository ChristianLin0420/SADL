from analyze import *
import json


def verify():
    r = pd.read_csv(O / "roots.csv")
    p = pd.concat([pd.read_csv(a) for a in B.glob("parity*.csv")])
    assert len(p) == 256
    p.to_csv(O / "parity.csv", index=False)
    g = pd.concat([pd.read_csv(a) for a in B.glob("single*.csv")])
    assert len(g) == 960
    g.to_csv(O / "single.csv", index=False)
    q = pd.concat([pd.read_csv(O / f"choices{j}.csv") for j in range(3)])
    q = q[(~q.train) & (q.root < 256)].merge(
        g, on=["root", "choice"], validate="many_to_one"
    )
    assert (q.success == (q.batch4 > 0)).all()
    h = q[q.method == "host"].set_index("root")
    assert (p.set_index("root").loc[h.index].batch1 == h.batch1).all()
    q["ok"] = (q.batch1 > 0).astype(int)
    q["change"] = q.ok - (q.root.map(h.batch1) > 0).astype(int)
    q["won"] = q.change == 1
    q["lost"] = q.change == -1
    a = q.groupby("method")[["ok", "success", "won", "lost"]].sum()
    print(a)
    a.to_csv(O / "sensitivity.csv")
    print("flip", ((g.batch1 > 0) != (g.batch4 > 0)).sum(), "max", p.maxdiff.max())
    print(
        "total by fit",
        q[q.method.isin(["host", "restricted", "extended", "observed_endpoint"])]
        .groupby(["seed", "method"])[["ok", "success", "oracle"]]
        .sum(),
    )
    v = r[r.root < 256]
    print(
        "natural",
        v.groupby("seed").agg(
            hit=("hit", lambda a: (a > 0).sum()),
            oracle=("winning", lambda a: (a > 0).sum()),
            n=("root", "size"),
        ),
    )
    print(
        "pairs",
        r[r.root >= 256]
        .groupby("root")
        .winning.apply(lambda a: sum(a > 0))
        .value_counts(),
    )
    print(
        r[r.pose == 1].groupby("factor")[["conflict", "same_queue", "rejected"]].sum()
    )
    print(
        pd.read_csv(O / "history.csv")
        .query("conflict==1")
        .groupby("step")[["success", "disagree"]]
        .mean()
    )
    print(
        pd.read_csv(O / "patch.csv")
        .groupby(["key", "random"])[["success", "switch"]]
        .mean()
    )
    print(pd.read_csv(O / "projection.csv").groupby(["axis", "basis"]).fraction.mean())
    print(
        pd.read_csv(O / "cem.csv")
        .groupby("iteration")[["minimum", "elite_mean", "spread", "first_to_return"]]
        .mean()
    )
    print(
        pd.read_csv(O / "geometry.csv").query("step==100 and layer=='code'")[
            ["min_angle", "obj_cca", "arm_cca", "block_null", "block_rf"]
        ]
    )
    check = [
        list(map(int, line.split()[1:]))
        for f in B.glob("check*.log")
        for line in f.read_text().splitlines()
        if line.startswith("checked ")
    ]
    assert sorted(a[0] for a in check) == list(range(512))
    print("replays", np.sum(check, 0))
    pd.DataFrame(check, columns=["root", "checked", "conflict"]).to_csv(
        O / "checks.csv", index=False
    )
    data = []
    for f in B.glob("push*.npz"):
        a = np.load(f)
        i = int(f.stem[4:])
        k = int(a["b"])
        original = np.load(B / f"root{i}.npz")
        assert np.array_equal(a["x"][2:], original["x"][k, 2:])
        x = np.stack([original["hits"][k], a["hits"]]) > 0
        data.append([i, k, int(conflict(x)), a["attempt"].item()])
    assert len(data) == 64
    pd.DataFrame(data, columns=["root", "retained", "conflict", "rejected"]).to_csv(
        O / "pusher.csv", index=False
    )
    pd.DataFrame(
        [
            [f.stem, *json.loads(f.read_text())]
            for f in (B / "reset").glob("choice*.json")
        ],
        columns=["task", "gpu", "uuid", "torch", "pid"],
    ).to_csv(O / "devices.csv", index=False)


if __name__ == "__main__":
    verify()
