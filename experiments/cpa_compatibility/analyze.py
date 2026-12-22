"""Compute paired, seed-aware evidence from the frozen research outputs."""

import numpy as np, csv, json
from pathlib import Path

O = Path("docs/mh_peira/conditional/compatibility")
seeds = [*range(7520, 7524), *range(7530, 7534)]


def save(name, v):
    with (O / f"{name}.csv").open("w") as f:
        w = csv.DictWriter(f, list(v[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(v)


def read(tag):
    return dict(np.load(O / f"{tag}.npz"))


def run():
    panels = ["dev", "paired", "natural", "conflict"]
    d = {k: read(k + "_truth") for k in ["fit"] + panels}
    labs = []
    Y = {}
    hashes = []
    for tag, a in d.items():
        y = Y[tag] = a["y"][..., -1].astype(bool)
        if tag == "natural":
            large = (
                np.linalg.norm(a["goal"][:, 2:4] - a["initial"][:, 2:4], axis=1) >= 20
            )
            Y[tag] = y[:, None]
            continue
        hashes.extend(a["hashes"].ravel())
        v = a["weak"]

        def pos(x):
            l = x[:, 0] & ~x[:, 1]
            r = x[:, 1] & ~x[:, 0]
            return l[:, :, None] & r[:, None, :]

        def conf(x):
            return x.any(2).all(1) & ~x.all(1).any(1)

        c = pos(y)
        w = pos(v)
        u = conf(y)
        b = conf(v)
        labs.append(
            dict(
                panel=tag,
                scenes=len(y),
                conflicts=u.sum(),
                proxy=b.sum(),
                joint=(u & b).sum(),
                support=y.any(-1).mean(),
                uniform=y.mean(),
                agreement=(v == y).mean(),
                physical=c.sum(),
                visual=w.sum(),
                overlap=(c & w).sum(),
                precision=(c & w).sum() / w.sum(),
                recall=(c & w).sum() / c.sum(),
            )
        )
        if tag == "conflict":
            assert u.all()
    assert len(hashes) == len(set(hashes))
    assert np.array_equal(
        d["conflict"]["id"],
        [
            int(r["id"])
            for r in csv.DictReader(open(O / "screen.csv"))
            if int(r["conflict"])
        ][:128],
    )
    save("labels", labs)
    print(labs, flush=True)
    results = []
    checks = []
    metrics = {}
    ablation = []
    for seed in seeds:
        fit = read(f"{seed}_fit")
        names = list(fit["names"])
        scores = {tag: read(f"{seed}_{tag}") for tag in panels}
        assert np.diff(fit["hist"], axis=0).max() < 1.1e-9
        probes = read(f"{seed}_probes")
        fact = read(f"{seed}_factors")
        for j, k in enumerate(names):
            audit = np.stack([v["audit"][j] for v in scores.values()])
            checks.append(
                dict(
                    seed=seed,
                    method=k,
                    global_norm=fit["norms"][j, 0],
                    context_norm=fit["norms"][j, 1],
                    max_local=audit[:, 0].max(),
                    drift=fit["drift"][j],
                    initial=fit["hist"][0, j],
                    final=fit["hist"][-1, j],
                    replay_max=audit[:, 1].max(),
                    mismatches=int(audit[:, 2].sum()),
                )
            )

        def selected(q, tag):
            return np.take_along_axis(Y[tag], q.argmax(-1, keepdims=True), axis=2)[
                ..., 0
            ]

        for tag in ["paired", "conflict", "natural"]:
            main = scores[tag]["scene_context"]
            for var, alt in [
                ("off", fact[tag]),
                ("permuted", fact[tag + "_wrong"]),
                ("global", scores[tag]["scene_global"]),
                ("generic", scores[tag]["generic"]),
            ]:
                a = selected(main, tag)
                b = selected(alt, tag)
                ablation.append(
                    dict(
                        seed=seed,
                        tag=tag,
                        alt=var,
                        total=a.size,
                        changed=(main.argmax(2) != alt.argmax(2)).sum(),
                        wins=(a & ~b).sum(),
                        losses=(b & ~a).sum(),
                    )
                )
        for k in names + ["B", "H", "S"]:
            m = {}
            for tag in panels:
                q = scores[tag][k]
                y = Y[tag]
                assert q.shape == y.shape and np.isfinite(q).all()
                sel = selected(q, tag)
                m[tag] = sel.mean(1)
                if tag == "natural":
                    m["large"] = m[tag][large]
                    m["small"] = m[tag][~large]
                if tag == "conflict":
                    gap = np.where(y, q, -np.inf).max(2) - np.where(~y, q, -np.inf).max(
                        2
                    )
                    m["both"] = sel.all(1).astype(float)
                    m["robust"] = (gap.min(1) > 0.02).astype(float)
                    m["worst"] = gap.min(1)
                    m["switch"] = (q.argmax(2)[:, 0] != q.argmax(2)[:, 1]).astype(float)
                    m["oracle_gap"] = 1 - m[tag]
            for i, q in enumerate(["agent", "block", "rotation"]):
                if k in probes:
                    r = probes[k]
                    m[q] = (r[1:] if len(r) > 1 else r)[:, i].mean(0)
                    m["no_goal_" + q] = r[0, i]
                else:
                    src = (
                        json.loads((O / "continuations.json").read_text())[str(seed)][k]
                        if (O / "continuations.json").exists()
                        else json.loads(
                            (O.parent / "capacity" / f"{seed}_sweep.json").read_text()
                        )[k]
                    )
                    m[q] = m["no_goal_" + q] = np.array(src[q])
            results.append(
                dict(seed=seed, method=k, **{t: v.mean() for t, v in m.items()})
            )
            metrics.setdefault(k, []).append(m)
    save("fit_checks", checks)
    save("seeds", results)
    save("ablation", ablation)
    M = {k: {t: np.stack([a[t] for a in v]) for t in v[0]} for k, v in metrics.items()}
    save(
        "means",
        [dict(method=k, **{t: x.mean() for t, x in v.items()}) for k, v in M.items()],
    )
    ref = max(["ordinary", "direct", "generic"], key=lambda k: M[k]["dev"].mean())
    print(
        "reference",
        ref,
        "large",
        large.sum(),
        "natural support",
        Y["natural"].any(2).mean(),
    )
    rng = np.random.default_rng(253702)

    def weights(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=20000) / n

    sw = weights(len(seeds))
    comp = []
    for k, t in [
        ("scene_global", "robust"),
        ("generic", "robust"),
        (ref, "natural"),
        (ref, "small"),
        ("B", "agent"),
        (ref, "paired"),
        ("scene_global", "both"),
        ("generic", "both"),
        ("B", "natural"),
        ("H", "natural"),
        ("scene_global", "natural"),
        ("generic", "natural"),
        ("B", "rotation"),
        ("generic", "paired"),
    ]:
        x = M["scene_context"][t] - M[k][t]
        v = np.sum((sw @ x) * weights(x.shape[1]), 1)
        lo, hi, sl, sh = np.quantile(v, [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6])
        comp.append(
            dict(
                ref=k,
                metric=t,
                n=x.shape[1],
                value=x.mean(),
                lo=lo,
                hi=hi,
                simlo=sl,
                simhi=sh,
                primary=int(len(comp) < 6),
                wins=(x > 0).sum(),
                losses=(x < 0).sum(),
            )
        )
    save("contrasts", comp)
    print(comp[:6])
    print("visual prerequisite", all(c["simlo"] > 0 for c in comp[:2]))


if __name__ == "__main__":
    run()
