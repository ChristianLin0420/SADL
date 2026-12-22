"""CPU-only, paired physical decisions and statistical uncertainty."""

import json, hashlib, csv
from pathlib import Path
import numpy as np

J = Path("docs/mh_peira/conditional/interaction")
O = J.parent / "margin"
S = range(7520, 7524)
K = "B H S RC RF absolute ordinary direct sum free CPA latent".split()
A = ["rotation", "translation"]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(k, rows):
    with open(O / (k + ".csv"), "w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def arr(p):
    return np.load(p)


def ridge(z, y):
    x = z.astype("d")
    x = (x - x[:512].mean(0)) / x[:512].std(0).clip(0.01)
    y = (y - y[:512].mean(0)) / y[:512].std(0).clip(0.01)
    w = np.linalg.solve(
        x[:512].T @ x[:512] + 5 * np.eye(x.shape[1]), x[:512].T @ y[:512]
    )
    return ((x[512:] @ w - y[512:]) ** 2).reshape(256, 2, -1).mean((1, 2))


def choose(u, s):
    return np.take_along_axis(u, s.argmax(-1, keepdims=True), -1)[..., 0]


def components(u, s):
    v = choose(u, s).mean(1)
    swap = choose(u, s[:, ::-1]).mean(1)
    best = np.maximum(v, swap)
    oracle = u.max(-1).mean(1)
    return v, oracle - best, best - v, swap


def main():
    for k in A:
        assert sha(J / f"{k}_truth.npz") == read(J / f"{k}.json")["truth"]
    assert (
        sha(J / "val_truth.npz")
        == read(J / "validation.json")["hashes"][
            "docs/mh_peira/conditional/interaction/val_truth.npz"
        ]
    )
    u = np.concatenate([arr(J / f"{k}_truth.npz")["y"][..., 8] for k in A])
    d = np.concatenate([arr(O / f"{k}_damped.npz")["y"][..., 8] for k in A])
    val = arr(J / "val_truth.npz")
    large = np.linalg.norm(val["initial"][:, 2:4] - val["goal"][:, 2:4], axis=1) >= 20
    y = val["outcomes"][:, :32, 9]
    label = arr(O / "probes.npz")["source"].reshape(-1, 5)
    gap = u.max(2).mean(1) - u.mean(1).max(1)
    print(
        "oracle",
        u.max(2).mean(),
        d.max(2).mean(),
        y.max(1).mean(),
        "conflict",
        sum(gap > 0),
        "damping diff",
        (u != d).mean(),
    )
    values = {}
    seeds = []
    steps = []
    blocks = []
    audit = []
    for s in S:
        rep = read(O / f"{s}_replay.json")
        assert set(rep) == set(K) and max(r["error"] for r in rep.values()) < 3e-6
        f = read(O / f"{s}_audit.json")
        assert (np.array(f["trial"]) < f["loss"]).all()
        for k in ["RC", "RF"]:
            pair = arr(O / f"{s}_{k}_aux.npz")
            a, b = pair["aux"][256:], pair["alt"][256:]
            audit.append(
                dict(
                    seed=s,
                    mode=k,
                    aux=choose(u, a).mean(),
                    tint=choose(u, b).mean(),
                    change=(a.argmax(2) != b.argmax(2)).mean(),
                )
            )
        for k in K + ["original_B", "original_H"]:
            if k.startswith("original_"):
                p = J / "score" / f"{s}_{k[-1]}.npz"
                assert sha(p) == read(p.with_suffix(".json"))["sha"]
                scores = arr(p)
                nat = scores["sw"][:, :32]
                m = np.concatenate([scores[tag + "_score"] for tag in A])
                if k == "original_B":
                    m = arr(O / f"{s}_clean.npz")["matched"]
                    assert choose(u, m).mean() == f["success"]
            else:
                rec = read(O / f"{s}_{k}_fit.json")
                path = O / f"{s}_{k}_scores.npz"
                assert sha(path) == rec["sha"]
                for i, h in enumerate(rec["updates"]):
                    assert np.all(np.array(h["after"]) < h["before"])
                    if i:
                        assert h["before"] == rec["updates"][i - 1]["after"]
                    steps.append(
                        dict(
                            seed=s,
                            mode=k,
                            update=i + 1,
                            l1=h["after"][0],
                            l2=h["after"][-1],
                            mixture=h["mixture"],
                            step=h["step"],
                            halvings=h["halvings"],
                        )
                    )
                scores = arr(path)
                nat = scores["natural"]
                m = scores["matched"].reshape(256, 2, 32)
            v, sel, asg, swap = components(u, m)
            n = choose(y, nat)
            r = dict(
                natural=n,
                large=n[large],
                small=n[~large],
                matched=v,
                rotation=v[:128],
                translation=v[128:],
                selection=sel,
                assignment=asg,
                swap=swap,
                conflict=v[gap > 0],
                both=(v[gap > 0] == 1).astype(float),
            )
            if k in K:
                a = scores["tint"].reshape(m.shape)
                z = scores["source"]
                dam = scores["damped"].reshape(m.shape)
                r.update(
                    tint=choose(u, a).mean(1),
                    change=(a.argmax(2) != m.argmax(2)).mean(1),
                    damped=choose(d, dam).mean(1),
                    pusher=ridge(z, label[:, :2]),
                    orientation=ridge(
                        z, np.stack([np.sin(label[:, 4]), np.cos(label[:, 4])], 1)
                    ),
                )
                if k in ["CPA", "latent", "sum", "direct", "absolute", "ordinary"]:
                    assert rec["drift"] == 0
                    np.testing.assert_array_equal(
                        z[:, :16], arr(O / f"{s}_B_scores.npz")["source"][:, :16]
                    )
                for i in range(256):
                    blocks.append(
                        dict(
                            seed=s,
                            mode=k,
                            panel=A[i // 128],
                            index=i % 128,
                            success=v[i],
                            selection=sel[i],
                            assignment=asg[i],
                            gap=gap[i],
                            swapped=swap[i],
                            damped=r["damped"][i],
                            tint=r["tint"][i],
                        )
                    )
                seeds.append(
                    dict(seed=s, mode=k, **{j: w.mean() for j, w in r.items()})
                )
            values.setdefault(k, []).append(r)
    table("seeds", seeds)
    table("updates", steps)
    table("blocks", blocks)
    table("auxiliary", audit)
    V = {
        k: {j: np.stack([r[j] for r in rows]) for j in rows[0]}
        for k, rows in values.items()
    }
    means = []
    for k in V:
        row = dict(mode=k, **{j: V[k][j].mean() if j in V[k] else "" for j in V["CPA"]})
        print(k, " ".join(f"{v:.4f}" for v in list(row.values())[1:] if v != ""))
        means.append(row)
    table("summary", means)
    rng = np.random.default_rng(28631)

    def weights(n):
        return rng.multinomial(n, np.ones(n) / n, size=20000).astype("f") / n

    sw = weights(4)
    cw = {n: weights(n) for n in [128, 76, 52, 16]}
    cw[256] = np.hstack([cw[128], weights(128)]) / 2
    comparisons = []
    tests = ["natural", "large", "small", "matched", "pusher"]
    primary = ["ordinary", "direct", "B", "H"]
    for k, b in [("CPA", q) for q in V if q != "CPA"] + [
        ("B", "original_B"),
        ("H", "original_H"),
    ]:
        for j, w in V[b].items():
            delta = V[k][j] - w
            draws = ((sw @ delta.astype("f")) * cw[delta.shape[1]]).sum(1)
            alpha = 0.025 / (len(primary) * len(tests))
            lo, hi, simlo, simhi = np.quantile(draws, [0.025, 0.975, alpha, 1 - alpha])
            comparisons.append(
                dict(
                    method=k,
                    ref=b,
                    endpoint=j,
                    diff=delta.mean(),
                    lo=lo,
                    hi=hi,
                    simlo=simlo,
                    simhi=simhi,
                    primary=int(b in primary and j in tests and k == "CPA"),
                    wins=int((delta > 0).sum()),
                    losses=int((delta < 0).sum()),
                )
            )
    table("contrasts", comparisons)


if __name__ == "__main__":
    main()
