"""Portable checks without model files or visual data."""

from .analysis import *


def run():
    gpu = [read(p) for p in D.glob("*device.json")]
    assert (
        len(gpu) == 5
        and {g["physical_gpu"] for g in gpu} == {0}
        and len({g["cuda_uuid"] for g in gpu}) == 1
    )
    print(len(gpu), "GPU 0 receipts", gpu[0]["cuda_uuid"])
    old = read(D.parents[2] / "gate2a4/finals.json")
    assert len(old) == 40 and {k: v["weights"] for k, v in old.items()} == read(
        D / "inputs.json"
    )
    data = read(D / "split.json")
    b = np.load(D / "bank.npz")
    assert len(set(data["episodes"])) == 1536 and np.array_equal(
        data["episodes"][1280:], b["episodes"]
    )
    assert b["train_index"].max() < 512 and b["commands"].shape == (256, 33, 5, 5, 2)
    z = pd.read_csv(D / "training.csv")
    assert len(z) == 2880 and np.isfinite(z.select_dtypes("number")).all().all()
    for s in SEEDS:
        for m in METHODS[2:]:
            r = read(D / f"{s}_{m}.json")
            a = np.linalg.eigvalsh(r["mask"])
            assert (
                a.min() >= -1e-6
                and a.max() <= 1.000001
                and a.sum() <= 2.000001
                and r["leak"] <= 0.100001
            )
    print("40 source weights, 30 fits, 2880 updates and mask constraints verified")
    df = pd.read_csv(D / "decisions.csv.gz")
    assert len(df) == 10 * 5 * 7 * 256 and df.choice.max() < 32 and df.choice.min() >= 0
    assert len(pd.read_csv(D / "routes.csv.gz")) == 2400
    truth = load()
    assert np.array_equal(
        truth["success"],
        ((truth["agent"] ** 2 + truth["block"] ** 2) < 400)
        & (truth["angle"] < np.pi / 9),
    )
    for (s, m, h), g in df.groupby(["seed", "method", "head"]):
        a = np.load(D / f"scores_{s}_{m}.npz")
        ref = np.load(D / f"ref_{s}.npz")
        c, ok = choose(
            a[h.removeprefix("cap_")][:, :32],
            ref["move"][:, :32],
            ref["native"][:, :32].argmin(1),
            h.startswith("cap_"),
        )
        g = g.sort_values("task")
        assert np.array_equal(g.choice, c) and ok.any(1).all()
        for k in ["net", "path", "success", "agent", "block", "angle"]:
            np.testing.assert_allclose(g[k], truth[k][np.arange(256), c], atol=1.0e-8)
    print(
        "8448 simulator sequences, 89600 paired choices and 2400 isolated motion rows verified"
    )
    t = pd.read_csv(D / "intervals.csv")
    assert len(t) == 108 and ((t.lo <= t["mean"]) & (t["mean"] <= t.hi)).all()
    print("108 simultaneous contrasts verified")


if __name__ == "__main__":
    run()
