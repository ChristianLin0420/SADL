from .report import *


def probe():
    rows = []
    for k, a in enumerate(labels):
        for s in seeds:
            tables = [
                dict(np.load(W / "scores" / f"probe{s}_{k}_{i}.npz"))
                for i in (224, 240)
            ]
            d = {key: np.concatenate([v[key] for v in tables]) for key in tables[0]}
            t = get(s, k, "test")
            y = t["y"][1024:].astype(float)
            ref = d["correct"].argmax(-1)
            q = d["y"].astype(float).reshape(-1, 2, 16)
            np.testing.assert_array_equal(
                np.stack([q[:, 0, :8], q[:, 1, 8:]], 1).reshape(-1, 8), y
            )
            for key in [
                "base",
                "correct",
                "swap",
                "light",
                "common",
                "joint",
                "jointbase",
            ]:
                p = d[key]
                joint = key.startswith("joint")
                yy = d["y"] if joint else y
                v = chosen(yy, p)
                rec = dict(
                    menu=a,
                    seed=s,
                    method=key,
                    value=v.mean(),
                    soft=expected(yy, p).mean(),
                    ceiling=yy.max(1).mean(),
                )
                if joint:
                    u = p.reshape(-1, 2, 16)
                    diff = q[:, 0] - q[:, 1]
                    delta = u[:, 0] - u[:, 1]
                    true = (diff[:, :, None] - diff[:, None, :]) == 2
                    pred = delta[:, :, None] - delta[:, None, :]
                    rec.update(
                        reversal_roots=true.any((1, 2)).sum(),
                        comparisons=true.sum(),
                        accuracy=((pred > 0) + 0.5 * (pred == 0))[true].mean(),
                    )
                else:
                    rec["flip"] = (p.argmax(1) != ref).mean()
                    rec["batch_mismatch"] = (
                        ref != t[lock[str(k)]["primary"]][1024:].argmax(1)
                    ).sum()
                rows.append(rec)
    write("probes", rows)


def official():
    def read(p):
        d = json.loads(p.read_text())["episodes"]
        assert len(d) == 100
        return np.asarray([(r["episode"], r["start_step"]) for r in d]), np.asarray(
            [bool(r["success"]) for r in d]
        )

    ids, ref = read(W.parent / "verified/run/sadl3072_seed0/evaluation.txt.json")
    rows = []
    for s in seeds:
        for k, a in enumerate(labels):
            for arm in ["primary", "best"]:
                tag = f"{s}_{k}_{arm}"
                idx, y = read(W / f"eval/{tag}_seed0/evaluation.txt.json")
                np.testing.assert_array_equal(idx, ids)
                d = json.loads((W / f"eval/{tag}.jsonl").read_text())
                assert d["key"] == lock[str(k)][arm]
                rows.append(
                    dict(
                        seed=s,
                        menu=a,
                        arm=arm,
                        model=d["key"],
                        seconds=d["seconds"],
                        reference=ref.sum(),
                        wins=y.sum(),
                        gained=(y > ref).sum(),
                        lost=(y < ref).sum(),
                        changed=(np.array(d["ix"]) != 0).sum(),
                    )
                )
    write("official", rows)


def live():
    d = [dict(np.load(W / f"live{j}.npz")) for j in range(4)]
    order = np.argsort(np.concatenate([a["ixblock"] for a in d]))
    ix, hit = [
        np.concatenate([a[key] for a in d]).reshape(-1, 16, 13)[order].reshape(-1, 13)
        for key in ["ix", "hit"]
    ]
    assert ix.shape == (1024, 13)
    rows = []
    l = 1
    for k, a in enumerate(labels):
        for s in seeds:
            d = get(s, k, "test")
            y = d["y"][:1024]
            for mode in ["primary", "best"]:
                r = hit[:, 0]
                v = hit[:, l]
                idx = ix[:, l].copy()
                if k:
                    idx[idx > 0] -= 7
                assert idx.min() >= 0 and idx.max() < 8
                rows.append(
                    dict(
                        menu=a,
                        seed=s,
                        arm=mode,
                        release=r.sum(),
                        wins=v.sum(),
                        success=v.mean(),
                        gain=(v > r).sum(),
                        lost=(v < r).sum(),
                        ref_mismatch=(r != y[:, 0]).sum(),
                        action_mismatch=(
                            idx != d[lock[str(k)][mode]][:1024].argmax(1)
                        ).sum(),
                        same_action_mismatch=(v != y[np.arange(len(y)), idx]).sum(),
                    )
                )
                l += 1
    write("live", rows)
    np.savez_compressed(H / "online.npz", ix=ix, hit=hit)


def support():
    index = []
    rows = []
    for k, n in [(0, 192), (1, 288)]:
        d = [np.load(W / "blocks" / f"{k}_{i:03d}.npz") for i in range(n)]
        ix = np.concatenate([f["ids"] for f in d])
        if k:
            assert np.array_equal(ix, np.arange(120000, 122304))
        else:
            assert len(set(ix[:, 0])) == 3072
            assert not set(ix[:, 0]) & set(np.load(W.parent / "return/index.npy")[:, 0])
            write("native_index", pd.DataFrame(ix, columns=["episode", "start"]))
        y = np.concatenate([f["hit"].any(-1) for f in d]).astype(float)
        if k:
            y = np.stack([y[::2, :15], y[1::2, 15:]], 1).reshape(-1, 15)
        for j, label in enumerate(labels):
            q = y[:, np.r_[0, 8:15] if j else np.arange(8)]
            splits = np.split(q, [2048, 2560, 3584] if k else [1024, 1280, 2048])
            for name, x in zip(["train", "val", "cert", "test"], splits):
                v = dict(
                    domain="paired" if k else "native",
                    menu=label,
                    split=name,
                    n=len(x),
                    ref=x[:, 0].mean(),
                    uniform=x.mean(),
                    oracle=x.max(1).mean(),
                    mixed=(np.ptp(x, 1) > 0).sum(),
                )
                if k:
                    pair = x.reshape(-1, 2, 8)
                    v["conflict"] = (
                        (pair.max(2).min(1) > 0) & (pair.min(1).max(1) == 0)
                    ).sum()
                if name != "train":
                    z = get(3072, j, name)["y"]
                    np.testing.assert_array_equal(x, z[-len(x) :] if k else z[: len(x)])
                rows.append(v)
    write("support", rows)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        globals()[name]()
