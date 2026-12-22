"""Read-only evaluation from development score arrays. No training dependencies."""

from pathlib import Path
import csv, json, hashlib, sys
import numpy as np

O = Path("docs/mh_peira/conditional/capacity")


def tab(name, rows):
    with (O / (name + ".csv")).open("w") as file:
        w = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def rows(name):
    return list(csv.DictReader(open(O / f"{name}.csv")))


def read(p):
    return json.loads((O / p).read_text())


def get(tag):
    return dict(np.load(O / f"{tag}_truth.npz"))


def chosen(y, q):
    return np.take_along_axis(y, q.argmax(-1, keepdims=True), -1)[..., 0]


def evaluate(a, goal):
    delta = a[..., :5] - goal[:, None, None, :5]
    return (
        (np.linalg.norm(delta[..., :4], axis=-1) < 20)
        & (abs(np.angle(np.exp(1j * delta[..., 4]))) < np.pi / 9)
    ).astype(float)


def pairs(u):
    b = u[:, 0].astype(float) - u[:, 1].astype(float)
    return (b[:, :, None] > 0) & (b[:, None, :] < 0)


def split(u, s):
    r = chosen(u, s).mean(-1)
    flip = chosen(u, s[:, ::-1]).mean(-1)
    optimal = u.max(2).mean(1)
    return r, optimal - np.maximum(r, flip), np.maximum(0, flip - r)


def basics():
    d = get("dev")
    shift = get("shift")
    natural = get("natural")
    conf = get("conflict")
    np.testing.assert_equal(d["hashes"], shift["hashes"])
    np.testing.assert_equal(d["actions"], shift["actions"])
    np.testing.assert_equal(d["states"], shift["states"])
    np.testing.assert_equal(d["states"][:, :, 2:], get("arm")["states"][:, :, 2:])
    assert (
        len(
            set(
                np.concatenate(
                    [get(k)["hashes"].ravel() for k in ["dev", "fit", "conflict"]]
                )
            )
        )
        == 1280
    )
    assert (
        list(conf["id"])
        == [int(r["id"]) for r in rows("screen") if int(r["conflict"])][:128]
    )
    assert (
        hashlib.sha256((O / "natural_truth.npz").read_bytes()).hexdigest()
        == "f18113f6f1201a1966b58f363d3593452b806fc6a223075e896fbe64f4515de5"
    )
    labels = []
    for tag in ["fit", "dev", "conflict", "shift"]:
        v = get(tag)
        u = v["y"][..., 8]
        np.testing.assert_equal(u, evaluate(v["y"], v["goal"]))
        c = pairs(u)
        w = pairs(v["weak"])
        g = u.max(2).mean(1) - u.mean(1).max(1)
        if tag == "conflict":
            assert (g == 0.5).all()
        labels.append(
            dict(
                panel=tag,
                n=len(u),
                oracle=u.max(-1).mean(),
                uniform=u.mean(),
                conflicts=int((g > 0).sum()),
                eligible=int(c.any((1, 2)).sum()),
                agreement=(u == v["weak"]).mean(),
                visual=w.sum(),
                physics=c.sum(),
                overlap=(c & w).sum(),
                precision=(c & w).sum() / w.sum(),
                recall=(c & w).sum() / c.sum(),
            )
        )
    tab("labels", labels)
    return (
        dict(
            dev=d["y"][..., 8],
            conflict=conf["y"][..., 8],
            shift=shift["y"][..., 8],
            arm=get("arm")["y"][..., 8],
            physics=evaluate(shift["y"], d["goal"]),
            goal=evaluate(d["y"], shift["goal"]),
            natural=natural["outcomes"][:, :32, 9],
        ),
        np.linalg.norm(natural["goal"][:, 2:4] - natural["initial"][:, 2:4], axis=1)
        >= 20,
    )


def metrics(outputs, k, u, large):
    s = {
        tag: outputs[k + "_" + tag].reshape(-1, 2, 32)
        for tag in ["dev", "shift", "arm", "tint", "conflict"]
    }
    n = chosen(u["natural"], outputs[k + "_natural"])
    v, sel, asg = split(u["dev"], s["dev"])
    c, cs, ca = split(u["conflict"], s["conflict"])
    q = s["conflict"]
    g = q[:, :, :, None] - q[:, :, None, :]
    a, b = g[:, 0], g[:, 1]
    mask = pairs(u["conflict"])

    def avg(r):
        return (r * mask).sum((1, 2)) / mask.sum((1, 2))

    result = dict(
        natural=n,
        large=n[large],
        small=n[~large],
        matched=v,
        sel=sel,
        asg=asg,
        conflict=c,
        both=(c == 1).astype(float),
        reversal=avg((a > 0) & (b < 0)),
        robust=avg((a > 0.02) & (b < -0.02)),
        wrong=avg(a <= b),
        weak=avg((a > b) & ((a <= 0) | (b >= 0))),
        arm=chosen(u["arm"], s["arm"]).mean(1),
        tint=chosen(u["dev"], s["tint"]).mean(1),
        physics=chosen(u["physics"], s["dev"]).mean(1),
        goal=chosen(u["goal"], s["shift"]).mean(1),
        joint=chosen(u["shift"], s["shift"]).mean(1),
        arm_change=(s["dev"].argmax(2) != s["arm"].argmax(2)).mean(1),
        tint_change=(s["dev"].argmax(2) != s["tint"].argmax(2)).mean(1),
    )
    np.testing.assert_allclose(
        result["reversal"] + result["wrong"] + result["weak"], 1.0
    )
    return result


def analyze(seeds, group, refit=False):
    u, large = basics()
    name = group + ("_refit" if refit else "")
    allrows = []
    V = {}
    sweeps = []
    checks = []
    for seed in seeds:
        archive = dict(np.load(O / f'{seed}_{"refit" if refit else "scores"}.npz'))
        if not refit:
            p = read(f"{seed}_sweep.json")
            for k, v in p.items():
                sweeps.append(
                    dict(seed=seed, method=k, **{q: np.mean(a) for q, a in v.items()})
                )
            for key, v in read(f"{seed}_optimization.json").items():
                checks.append(dict(seed=seed, method=key, **v))
                assert (
                    v["gap"] >= -1.0e-5
                    and v["norm"] <= 0.25001
                    and (key == "free" or v["drift"] < 1.0e-5)
                )
        for k in sorted(
            set(t.split("_natural")[0] for t in archive if t.endswith("_natural"))
        ):
            val = metrics(archive, k, u, large)
            if not refit:
                for tag in ["agent", "rotation", "block"]:
                    val[tag] = np.array(p["B" if k == "original" else k][tag])
            allrows.append(
                dict(seed=seed, method=k, **{j: v.mean() for j, v in val.items()})
            )
            V.setdefault(k, []).append(val)
    V = {
        k: {j: np.stack([r[j] for r in data]) for j in data[0]} for k, data in V.items()
    }
    table = [
        dict(method=k, **{j: t.mean() for j, t in v.items()}) for k, v in V.items()
    ]
    tab(name + "_seeds", allrows)
    tab(name + "_means", table)
    if not refit:
        tab(name + "_sweeps", sweeps)
        tab(name + "_solver", checks)
    rng = np.random.default_rng(61531)

    def weights(n):
        return rng.multinomial(n, [1 / n] * n, size=20000).astype("f") / n

    sw = weights(len(seeds))
    cw = {n: weights(n) for n in [24, 128, 76, 52]}
    cw[256] = np.stack([weights(128), weights(128)], 2).reshape(20000, 256) / 2
    stats = []
    power = []
    for k in V:
        if k == "CPA":
            continue
        for tag, t in V[k].items():
            z = V["CPA"][tag] - t
            dist = ((sw @ z.astype("f")) * cw[z.shape[1]]).sum(1)
            l, lo, hi, h = np.quantile(dist, [0.00125, 0.025, 0.975, 0.99875])
            primary = (
                k in ["ordinary", "direct", "B", "H"]
                and tag in ["natural", "large", "small", "matched", "agent"]
                and not refit
            )
            stats.append(
                dict(
                    ref=k,
                    endpoint=tag,
                    diff=z.mean(),
                    lo=lo,
                    hi=hi,
                    simlo=l,
                    simhi=h,
                    primary=int(primary),
                    wins=(z > 0).sum(),
                    losses=(z < 0).sum(),
                )
            )
            if primary:
                # Crossed random effects planning approximation, not observed confirmation power.
                a, b = z.shape
                interaction = z - z.mean(0) - z.mean(1)[:, None] + z.mean()
                noise = (interaction**2).sum() / ((a - 1) * (b - 1))
                vs = max(0, z.mean(1).var(ddof=1) - noise / b)
                vc = max(0, z.mean(0).var(ddof=1) - noise / a)
                for ns, nc in [(8, 512), (16, 1024), (32, 2048), (64, 4096)]:
                    m = (
                        24
                        if tag == "agent"
                        else int(
                            nc * {"large": 76 / 128, "small": 52 / 128}.get(tag, 1)
                        )
                    )
                    sd = np.sqrt(vs / ns + vc / m + noise / (ns * m))
                    power.append(
                        dict(
                            ref=k,
                            endpoint=tag,
                            seeds=ns,
                            scenes=m,
                            sd=sd,
                            seed_var=vs,
                            scene_var=vc,
                            residual=noise,
                        )
                    )
    tab(name + "_contrasts", stats)
    if power:
        tab(name + "_variance", power)
    print(
        name,
        [
            (
                r["method"],
                *[
                    round(r[v] * 100, 2)
                    for v in [
                        "natural",
                        "matched",
                        "both",
                        "reversal",
                        "physics",
                        "joint",
                    ]
                ],
            )
            for r in table
        ],
    )


if __name__ == "__main__":
    for group, start in [("archive", 7520), ("fresh", 7530)]:
        if group not in sys.argv and len(sys.argv) > 1:
            continue
        for refit in (False, True):
            if refit and not all(
                (O / f"{s}_refit.npz").exists() for s in range(start, start + 4)
            ):
                continue
            analyze(range(start, start + 4), group, refit)
