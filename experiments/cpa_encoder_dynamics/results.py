"""Paired development audit. No scene bootstrap substitutes for training seeds."""

from .mechanism import *


def calc():
    truth = {
        t: dict(np.load(O.parent / "compatibility" / f"{t}_truth.npz"))
        for t in ("paired", "conflict", "natural")
    }
    tv = np.load(O.parent / "interaction" / "val_truth.npz")
    truth["val"] = dict(y=tv["outcomes"], initial=tv["initial"], goal=tv["goal"])
    rows = []
    scenes = {}
    diags = []
    exposures = []
    feedback = []
    errs = {}
    effects = []
    for path in sorted(O.glob("score_*.json")):
        s, k = path.stem[6:].split("_", 1)
        d = read(path)
        v = d["paths"]["Z"]
        key = s + "_" + k
        meta = read(O / (key + ".json"))
        ln = dict(
            seed=s,
            arm=k,
            **{name: np.mean(val) for name, val in v.items()},
            **{"pre_" + name: np.mean(val) for name, val in d["paths"]["H"].items()},
            **d["response"],
        )
        errs[key] = v
        if meta.get("extra"):
            df = pd.DataFrame(meta["extra"])
            assert len(df) == 256
            exposures.append(
                dict(
                    arm=k,
                    accepted=df.accepted.sum(),
                    peak_anchor=df.drift.max(),
                    avg_anchor=df.drift.mean(),
                    step=df.step.mean(),
                    head=df.q.iloc[-1],
                    initial=df.loss[:32].mean(),
                    final=df.loss[-32:].mean(),
                )
            )
        probs = np.load(path.with_suffix(".npz"))
        for name, t in truth.items():
            Y = t["y"][..., -1].astype(bool)
            if Y.ndim == 2:
                Y = Y[:, None]
            dual = Y.shape[1] == 2
            valid = Y.any(2)
            for mode in ("", "_A"):
                q = probs[name + mode].reshape(Y.shape)
                idx = q.argmax(-1)
                score = q.max(-1)
                success = np.take_along_axis(Y, idx[..., None], -1)[..., 0]
                # Worst-case independent raw-score errors of <=.01, with ties adversarial.
                margin = np.where(Y, q, -np.inf).max(-1) - np.where(~Y, q, -np.inf).max(
                    -1
                )
                ok = margin > 0.02
                regret = valid.astype(float) - success
                joint = success.all(-1)
                overlap = Y.all(1).any(-1)
                conflict = valid.all(1) & ~Y.all(2).any(1)
                row = dict(
                    seed=s,
                    arm=k,
                    panel=name,
                    head="frozen" if mode else "refit",
                    n=len(idx),
                    available=valid.mean(),
                    success=success.mean(),
                    both=joint.mean(),
                    robust=ok.all(-1).mean(),
                    regret=regret.mean(),
                    brier=((q - Y) ** 2).mean(),
                    calibration=(score - success).mean(),
                    exclusive=(valid.all(1) & ~overlap).sum(),
                )
                if dual:
                    row.update(
                        changes=(idx[:, 0] != idx[:, 1]).mean(),
                        joint_possible=valid.all(1).mean(),
                        conflict=conflict.sum(),
                        excl_wins=(joint & ~overlap).sum(),
                    )
                    if name == "conflict":
                        assert conflict.all()
                else:
                    small = (
                        np.linalg.norm(t["goal"][:, 2:4] - t["initial"][:, 2:4], axis=1)
                        < 20
                    )
                    row.update(
                        small_n=small.sum(),
                        small=joint[small].mean(),
                        large=joint[~small].mean(),
                    )
                diags.append(row)
                if not mode:
                    ln[name] = row["success"]
                    ln[name + "_both"] = row["both"]
                    ln[name + "_robust"] = row["robust"]
                    if name == "natural":
                        ln["small"] = row["small"]
                        ln["large"] = row["large"]
                    scenes[key, name] = [idx, joint, ok.all(-1)]
                elif name == "natural":
                    ln["frozen_natural"] = row["success"]
        fb = O / f"feedback_{key}.npz"
        if fb.exists():
            q = np.load(fb)
            assert (
                q["maxdiff"] < 1.0e-6
                and (q["replay"] == scenes[key, "natural"][1][:128]).all()
            )
            item = dict(
                arm=k,
                n=len(q["sel"]),
                maxdiff=q["maxdiff"].item(),
                old_mismatch=(probs["closed"][:, 2] != q["replay"]).sum(),
            )
            for field in ["replay", "suffix", "renew"]:
                item[field] = q[field].sum()
                ln[field] = q[field].mean()
            feedback.append(item)
        rows.append(ln)
    save(pd.DataFrame(rows), "outcomes")
    save(pd.DataFrame(diags), "decision")
    save(pd.DataFrame(feedback), "feedback")
    save(pd.DataFrame(exposures), "exposure")
    for key in errs:
        if not key.startswith("7540_"):
            continue
        for base in [
            "101",
            "100",
            "base_on",
            "base_off",
            "replay_on",
            "replay_off",
            "direct_off",
            "learn_off",
            "shuffle_off",
        ]:
            comp = "7540_" + base
            if comp not in errs or key == comp:
                continue
            for tag in ["rotation", "agent", "block"]:
                a, b = [np.array(errs[j][tag]) for j in [key, comp]]
                effects.append(
                    dict(
                        arm=key[5:],
                        vs=base,
                        metric=tag,
                        mean=(b - a).mean(),
                        n=len(a),
                        wins=(b > a).sum(),
                        losses=(a > b).sum(),
                        disagree=(a != b).sum(),
                    )
                )
            for name in truth:
                (u, a, r), (v, b, q) = [scenes[j, name] for j in (key, comp)]
                for tag, left, right in [(name, a, b), (name + "_robust", r, q)]:
                    effects.append(
                        dict(
                            arm=key[5:],
                            vs=base,
                            metric=tag,
                            mean=left.mean() - right.mean(),
                            n=len(a),
                            wins=(left & ~right).sum(),
                            losses=(right & ~left).sum(),
                            disagree=(u != v).any(1).sum(),
                        )
                    )
    ef = pd.DataFrame(effects)
    save(ef, "paired")
    if all(("7540_" + k) in errs for k in ["base_off", "replay_off", "fixed_off"]):
        rng = np.random.default_rng(7540)
        unc = []
        for tag in [
            "rotation",
            "agent",
            "block",
            "natural",
            "small",
            "paired",
            "conflict",
            "suffix",
            "renew",
        ]:

            def metric(k):
                name = "7540_" + k + "_off"
                if tag in ["rotation", "agent", "block"]:
                    return -np.array(errs[name][tag])
                if tag in ["suffix", "renew"]:
                    f = O / f"feedback_{name}.npz"
                    return np.load(f)[tag] if f.exists() else np.array([])
                if tag == "small":
                    d = truth["natural"]
                    return scenes[name, "natural"][1][
                        np.linalg.norm(d["goal"][:, 2:4] - d["initial"][:, 2:4], axis=1)
                        < 20
                    ].astype(float)
                return scenes[name, tag][1].astype(float)

            for k in ["base", "replay"]:
                a, b = metric("fixed"), metric(k)
                if not len(a) or not len(b):
                    continue
                delta = a - b
                lo, hi = np.quantile(
                    delta[rng.integers(len(a), size=(20000, len(a)))].mean(1),
                    [0.0125, 0.9875],
                )
                unc.append(
                    dict(
                        metric=tag,
                        vs=k,
                        n=len(a),
                        delta=delta.mean(),
                        lo=lo,
                        hi=hi,
                        degenerate=delta.std() == 0,
                    )
                )
        save(pd.DataFrame(unc), "paired_intervals")
    main = pd.DataFrame(rows)
    print(
        main.query('seed=="7540"')[
            [
                "arm",
                "rotation",
                "agent",
                "block",
                "natural",
                "small",
                "conflict_both",
                "Z_cue_ridge",
                "Z_cue_frozen",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    if feedback:
        print(pd.DataFrame(feedback).to_string(index=False))


def representation():
    rows = []
    for f in sorted(O.glob("repr_*.json")):
        s, k = f.stem[5:].split("_", 1)
        d = read(f)
        a = dict(seed=s, arm=k, **{j: np.mean(v) for j, v in d["rotation"].items()})
        for key in set(d) - {"rotation"}:
            b = d[key]
            a[key + "_norm"] = np.mean(b["zero"])
            a[key + "_retained"] = b["spectrum"]["frac"]
            for head in ["refit", "fixed"]:
                if head not in b:
                    continue
                a[key + "_" + head] = np.mean(b[head]["cross"])
                a[key + "_" + head + "_gain"] = np.mean(b["zero"]) - np.mean(
                    b[head]["cross"]
                )
        rows.append(dict(sorted(a.items())))
    save(pd.DataFrame(rows), "representation")


if __name__ == "__main__":
    calc()
    representation()
