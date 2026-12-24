"""Portable CPU analysis of the development panels. Run from the SADL checkout."""

from pathlib import Path
import hashlib, json, csv
import numpy as np

J = Path("docs/mh_peira/conditional/interaction")
O = J / "score"
S = range(7520, 7524)
K = "A B EC EF TEC TEF H F C P Q N W Y D S U V K RC RF actions rgb".split()
PANELS = ["rotation", "translation"]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(k, x):
    (J / f"{k}.json").write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def table(k, rows):
    with (J / f"{k}.csv").open("w") as file:
        w = csv.DictWriter(
            file, list(dict.fromkeys(i for r in rows for i in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def group(rows, names):
    ans = []
    for key in dict.fromkeys(tuple(row[q] for q in names) for row in rows):
        g = [r for r in rows if tuple(r[q] for q in names) == key]
        ans.append(
            {
                **dict(zip(names, key)),
                **{
                    p: np.mean([r[p] for r in g])
                    for p in g[0]
                    if p not in [*names, "seed"]
                },
            }
        )
    return ans


def choose(a, i):
    return np.take_along_axis(a, i[..., None], axis=-1)[..., 0]


def center(x, axis=-1):
    return x - x.mean(axis, keepdims=True)


def ci(a):
    return np.quantile(a, [0.025, 0.975]).tolist()


def design():
    # Unconstrained, per-scene rank oracle. Stack output channels in the row dimension.
    x = np.load(J / "targets.npz")
    a = x["train"]
    scale = a.std((0, 1, 2), ddof=1).clip(0.01)
    mu = a.mean((0, 1, 2))
    rows = []
    panels = {}
    for k in ["train", *PANELS]:
        z = ((x[k] - mu) / scale).clip(-5, 5)
        q = center(z, 2)
        interaction = center(q, 1)
        summ = lambda a: (a * a).sum((0, 1, 2))
        rat = summ(interaction) / summ(q)
        panels[k] = dict(
            mixed=float(summ(interaction).sum() / summ(q).sum()),
            by_channel=rat.tolist(),
            pusher_fraction=float(
                summ(interaction)[:2].sum() / summ(interaction).sum()
            ),
        )
        for t in [1, 8]:
            w = q + (np.sqrt(t) - 1) * interaction
            flat = w.transpose(0, 1, 3, 2).reshape(len(z), 16, 32)
            u, s, v = np.linalg.svd(flat, full_matrices=False)
            for r in [1, 2, 4, 8, 16]:
                b = (
                    ((u[:, :, :r] * s[:, None, :r]) @ v[:, :r])
                    .reshape(len(z), 2, 8, 32)
                    .transpose(0, 1, 3, 2)
                )
                pred = b + (1 / np.sqrt(t) - 1) * center(b, 1)
                err = q - pred
                residual = center(err, 1)
                den = lambda x: (x * x).sum()
                np.testing.assert_allclose(
                    den(err) + (t - 1) * den(residual), den(s[:, r:]), atol=1e-8
                )
                rows.append(
                    dict(
                        panel=k,
                        t=t,
                        rank=r,
                        mixed=den(residual) / den(interaction),
                        shared=den(err - residual) / den(q - interaction),
                        ordinary=den(err) / den(q),
                        mse=np.mean(residual**2),
                    )
                )
        if k == "train":
            continue
        tr = read(J / (k + ".json"))
        assert tr["truth"] == sha(J / (k + "_truth.npz"))
        assert len(set(np.ravel(tr["hashes"]))) == 256
        truth = np.load(J / (k + "_truth.npz"))
        states = truth["states"]
        assert np.array_equal(states[:, 0, :2], states[:, 1, :2])
        assert (states[:, :, 5:] == 0).all()
        if k == "rotation":
            assert np.array_equal(states[:, 0, 2:4], states[:, 1, 2:4])
        else:
            assert np.array_equal(states[:, 0, 4], states[:, 1, 4])
        y = truth["y"]
        u = y[..., 8]
        v = u.max(2)
        both = v.min(1)
        common = u.min(1).max(1)
        gap = v.mean(1) - u.mean(1).max(1)
        assert np.array_equal(gap, (both - common) / 2)
        # Same sampled block indices preserve both poses and all commands.
        boot = np.random.default_rng(7529).choice(gap, (20000, len(gap))).mean(1)
        rgb = truth["labels"][..., 0]
        delta = x[k + "_cue"] - y[..., :5]
        # Relative pose is the training quantity. Also diagnose the fixed frame offset
        # of the T area centroid from its simulator anchor on held-out images.
        theta = x[k + "_cue"][..., 4]
        offset = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
        panels[k].update(
            relative_mae_deg=float(
                np.abs(np.angle(np.exp(1j * (delta[..., 4] - np.pi / 2)))).mean()
                * 180
                / np.pi
            ),
            anchor_mae=float(
                np.linalg.norm(delta[..., 2:4] - 41 * offset, axis=-1).mean()
            ),
            coverage=float(v.mean()),
            both=int(both.sum()),
            common=int(common.sum()),
            conflicts=int((gap > 0).sum()),
            G=float(gap.mean()),
            interval=ci(boot),
            proxy=float((rgb == u).mean()),
            mae_deg=float(
                np.abs(np.angle(np.exp(1j * delta[..., 4]))).mean() * 180 / np.pi
            ),
            pusher_mae=float(np.linalg.norm(delta[..., :2], axis=-1).mean()),
            block_mae=float(np.linalg.norm(delta[..., 2:4], axis=-1).mean()),
            contact=float(y[..., 7].mean()),
            shared=float(u.mean(1).max(1).mean()),
            per_pose=float(u.mean()),
        )
    val = np.load(J / "val_truth.npz")
    y = val["outcomes"][:, :32, 9]
    large = np.linalg.norm(val["initial"][:, 2:4] - val["goal"][:, 2:4], axis=1) >= 20
    panels["natural"] = dict(
        large=int(large.sum()),
        small=int((~large).sum()),
        coverage=float(y.max(1).mean()),
        proxy=float((y == x["natural"][:, :32]).mean()),
        idle=float(y[:, 0].mean()),
    )
    table("rank", rows)
    save("design", panels)
    return panels


def paired(q, u):
    best = q.argmax(-1)
    y = choose(u, best)
    loss = u.max(-1) - y
    # Gap and sharp row regret certificate from the full deployed scores.
    g = u.max(2).mean(1) - u.mean(1).max(1)
    e = center(q - u)
    m = center(e, 1)
    bound = np.sqrt(2) * np.linalg.norm(e, axis=2)
    assert (loss <= bound + 1e-6).all()
    flip = best[:, 0] != best[:, 1]
    contrast = y - choose(u, best[:, ::-1])
    return y.mean(1), dict(
        success=y.mean(),
        regret=loss.mean(),
        flip=flip.mean(),
        value_vs_row_exchange=contrast.mean(),
        both=y[g > 0].prod(1).mean(),
        critical=y[g > 0].mean(),
        vs_blind=y.mean() - u.mean(1).max(1).mean(),
        certificate=(bound.mean(1) < g).sum(),
        shared_mse=((e - m) ** 2).mean(),
        mixed_mse=(m * m).mean(),
        bound=bound.mean(),
    )


def analyze(keys=K, strict=True):
    if strict:
        audit = read(J / "provenance.json")
        assert len(audit["native"]) == 84
        for f, h in audit["native"].items():
            assert sha(O / f) == h
        for s in S:
            assert all(v["exact"] for v in read(J / f"{s}_replay.json").values())
            assert read(J / f"{s}_prefix_device.json")["physical_gpu"] == s % 2
    panels = design()
    val = np.load(J / "val_truth.npz")
    nat = val["outcomes"]
    large = np.linalg.norm(val["initial"][:, 2:4] - val["goal"][:, 2:4], axis=1) >= 20
    truth = {i: np.load(J / (i + "_truth.npz"))["y"][..., 8] for i in PANELS}
    raw, probes, matches, train, aux, events, choices = [], [], [], [], [], [], []
    results = {}
    spaces = dict(np.load(J / "subspace.npz"))
    hashes = set()
    for s in S:
        for k in keys:
            name = f"{s}_{k}"
            file = O / (name + ".npz")
            t = read(O / (name + ".json"))
            assert t["sha"] == sha(file)
            hashes.add(t["frames"])
            out = dict(np.load(file))
            state = dict(seed=s, key=k)
            res = {}
            a = out["sw"][:, :32]
            q = {
                "switch": a.argmax(1),
                "constant": out["constant"][:, :32].argmax(1),
                "moving": a[:, 1:].argmax(1) + 1,
                "random_bank": out["sw"][:, 32:].argmax(1) + 32,
            }
            if "fixed" in out:
                q["fixed"] = out["fixed"][:, :32].argmax(1)
                n = O / (name + "_native.npy")
                if strict or n.exists():
                    q["native"] = np.load(n)[:, :32].argmin(1)
            for rule, ix in q.items():
                end = nat[np.arange(128), ix]
                y = end[:, 9]
                res[rule] = y
                res[rule + "_id"] = ix
                err = end[:, :5] - val["goal"][:, :5]
                agent_hit = np.linalg.norm(err[:, :2], axis=1) < 20
                angle_hit = np.abs(np.angle(np.exp(1j * err[:, 4]))) < np.pi / 9
                object_hit = (np.linalg.norm(err[:, 2:4], axis=1) < 20) & angle_hit
                physical = (np.linalg.norm(err[:, :4], axis=1) < 20) & angle_hit
                np.testing.assert_array_equal(physical, y)
                raw.append(
                    dict(
                        **state,
                        rule=rule,
                        success=y.mean(),
                        agent_hit=agent_hit.mean(),
                        object_hit=object_hit.mean(),
                        pusher_only=(agent_hit & ~object_hit).mean(),
                        object_only=(object_hit & ~agent_hit).mean(),
                        both_miss=(~object_hit & ~agent_hit).mean(),
                        joint_miss=(object_hit & agent_hit & ~physical).mean(),
                        large=y[large].mean(),
                        small=y[~large].mean(),
                        idle=(ix == 0).mean(),
                        degrees=np.abs(np.angle(np.exp(1j * err[:, 4]))).mean()
                        * 180
                        / np.pi,
                        xy=np.linalg.norm(err[:, 2:4], axis=1).mean(),
                        pusher=np.linalg.norm(err[:, :2], axis=1).mean(),
                        regret=(
                            nat[:, 32:64, 9].max(1) - y
                            if rule == "random_bank"
                            else nat[:, :32, 9].max(1) - y
                        ).mean(),
                    )
                )
            results[s, k] = res
            if k in ("rgb", "actions"):
                continue
            rec = read(J / (name + ".json"))
            logs = rec["logs"]
            train.append(
                dict(
                    **state,
                    seconds=rec["seconds"],
                    peak_gib=rec["peak"] / 2**30,
                    **{
                        item: np.mean([row[item] for row in logs if item in row])
                        for item in [
                            "loss",
                            "norm",
                            "pred",
                            "svreg",
                            "ordinary",
                            "mixed",
                            "feature_grad",
                            "scale",
                            "slow",
                        ]
                        if any(item in row for row in logs)
                    },
                )
            )
            for panel in ["probe", "alt"]:
                for layer in ["Z", "H"]:
                    d = t[panel][layer]
                    row = dict(
                        **state,
                        panel=panel,
                        layer=layer,
                        rank=d["rank"],
                        motion_auc=d["motion_auc"],
                        angle_r2=np.mean(d["r2"][4:]),
                        xy_r2=np.mean(d["r2"][2:4]),
                        pusher_r2=np.mean(d["r2"][:2]),
                    )
                    for c in ["rotation", "agent", "block"]:
                        b = np.asarray(d[c]["error"])
                        row[c] = b.mean()
                        res[panel + layer + c] = b
                    probes.append(row)
            for axis, u in truth.items():
                base = out[axis + "_score"]
                win = choose(u, base.argmax(2))
                res[axis + "_id"] = base.argmax(2)
                for kind in ["score", "shift", "pose", "control", "pusher"]:
                    a = out[axis + "_" + kind]
                    y, m = paired(a, u)
                    if kind == "score":
                        res[axis] = y
                    change = choose(u, a.argmax(-1)) - win
                    matches.append(
                        dict(
                            **state,
                            axis=axis,
                            kind=kind,
                            changed=(a.argmax(2) != base.argmax(2)).mean(),
                            help=(change > 0).mean(),
                            harm=(change < 0).mean(),
                            **m,
                        )
                    )
                if axis + "_response" in out:
                    a = out[axis + "_response"]
                    svals = spaces[f"{s}_{k}_{axis}"]
                    value = svals.mean(0)
                    assert a[:, 1].mean() + 1e-6 >= value[3]
                    aux.append(
                        dict(
                            **state,
                            axis=axis,
                            zero=value[1],
                            basis=value[3],
                            excess=a[:, 1].mean() - value[3],
                            ordinary=a[:, 0].mean(),
                            mixed=a[:, 1].mean(),
                            pusher=a[:, 1, :2].mean(),
                            block=a[:, 1, 2:4].mean(),
                            angle=a[:, 1, 4:6].mean(),
                            goal=a[:, 1, 6:].mean(),
                        )
                    )
        a, b = results[s, "A"], results[s, "B"]
        rot = lambda x: x["probeZrotation"].mean()
        dif = rot(b) - rot(a)
        agent = (b["probeZagent"] - a["probeZagent"]).mean()
        events.append(
            dict(
                seed=s,
                A=rot(a),
                B=rot(b),
                change=dif,
                pusher_change=agent,
                acquired=rot(a) <= 0.90,
                lost=rot(a) <= 0.90 and dif >= 0.10 and agent <= 0.05,
            )
        )
        if strict:
            assert read(J / f"{s}_H.json")["model"] == read(J / f"{s}_D.json")["model"]
            np.testing.assert_array_equal(
                results[s, "H"]["switch_id"], results[s, "D"]["switch_id"]
            )
    assert len(hashes) == 1
    for label, rows, cols in [
        ("decisions", raw, ["key", "rule"]),
        ("probes", probes, ["key", "panel", "layer"]),
        ("matched", matches, ["key", "axis", "kind"]),
        ("auxiliary", aux, ["key", "axis"]),
        ("training", train, ["key"]),
    ]:
        table(label + "_seed", rows)
        table(label, group(rows, cols))
    table("acquisition", events)
    compare(results, keys, large)
    return results


def compare(results, keys, large):
    rng = np.random.default_rng(752083)
    n = 20000

    def weights(k):
        return rng.multinomial(k, np.ones(k) / k, size=n) / k

    seed = weights(4)
    w = {
        "natural": weights(128),
        "large": weights(int(large.sum())),
        "small": weights(int((~large).sum())),
        "agent": weights(24),
        "block": weights(24),
        "rotation": weights(24),
        "yaw": weights(128),
        "shift": weights(128),
    }

    def boot(name, a):
        return ((seed @ a) * w[name]).sum(1)

    def get(k, p):
        return np.stack([results[s, k][p] for s in S])

    m = []
    rows = []
    flips = []
    for k, b in [
        ("RC", "RF"),
        ("RC", "C"),
        ("RF", "F"),
        ("RC", "H"),
        ("C", "F"),
        ("C", "H"),
        ("C", "Y"),
        ("F", "H"),
        ("P", "Q"),
        ("P", "C"),
        ("V", "U"),
        ("C", "N"),
        ("C", "W"),
        ("C", "K"),
        ("C", "S"),
        ("EC", "EF"),
        ("EC", "B"),
        ("TEC", "TEF"),
        ("TEC", "H"),
        ("C", "B"),
        ("TEF", "H"),
    ]:
        if k not in keys or b not in keys:
            continue

        def delta(p):
            return get(k, p) - get(b, p)

        a = delta("switch")
        won = (a > 0).sum()
        lost = (a < 0).sum()
        changed = get(k, "switch_id") != get(b, "switch_id")
        for s, i in zip(S, range(4)):
            for j in np.where(changed[i])[0]:
                flips.append(
                    dict(
                        key=k,
                        ref=b,
                        seed=s,
                        scene=j,
                        large=int(large[j]),
                        chosen=get(k, "switch_id")[i, j],
                        base=get(b, "switch_id")[i, j],
                        delta=a[i, j],
                    )
                )
        rows.append(
            dict(
                key=k,
                ref=b,
                wins=won,
                harm=lost,
                changes=int(changed.sum()),
                discordance=(won + lost) / a.size,
                per_seed=" ".join(str(v) for v in a.mean(1)),
            )
        )
        primary = k == "C" and b in ("F", "H", "Y")

        def add(name, d, x, test=False):
            m.append(
                [
                    dict(
                        key=k,
                        ref=b,
                        measure=name,
                        estimate=float(d.mean()),
                        lo=ci(x)[0],
                        hi=ci(x)[1],
                        per_seed=" ".join(f"{q:.6f}" for q in d.mean(1)),
                    ),
                    x,
                    primary and test,
                ]
            )

        for name, d in [
            ("natural", a),
            ("large", a[:, large]),
            ("small", a[:, ~large]),
            ("agent", delta("probeZagent")),
            ("rotation", delta("probeZrotation")),
            ("block", delta("probeZblock")),
            ("yaw", delta("rotation")),
            ("shift", delta("translation")),
        ]:
            add(
                name,
                d,
                boot(name, d),
                name in ("natural", "large", "small", "agent", "rotation"),
            )
        g = delta("rotation")
        h = delta("translation")
        add("matched", np.c_[g, h], 0.5 * (boot("yaw", g) + boot("shift", h)), True)
        for name in ["fixed", "native", "constant"]:
            if name in results[7520, k] and name in results[7520, b]:
                add(name, delta(name), boot("natural", delta(name)))
    family = [x for x in m if x[2]]
    if family:

        def sd(x):
            return max(np.std(x, ddof=1), 1e-10)

        maxdev = np.max([abs(b - r["estimate"]) / sd(b) for r, b, t in family], axis=0)
        critical = np.quantile(maxdev, 0.95)
        for r, x, t in family:
            r.update(
                sim_lo=r["estimate"] - critical * sd(x),
                sim_hi=r["estimate"] + critical * sd(x),
            )
        save(
            "intervals",
            dict(draws=n, seed=752083, family=len(family), critical=float(critical)),
        )
    table("contrasts", [r for r, x, t in m])
    table("changes", rows)
    table("changed_actions", flips)


if __name__ == "__main__":
    analyze()
