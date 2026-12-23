"""Post-hoc descriptive audit. Only existing 14a05f6 predictions and action/label arrays."""

from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent
root = D.parent


def summarize(x):
    # Independent bootstrap samples over seed and root, preserving pairing.
    x = np.asarray(x, float)
    rng = np.random.default_rng(42117)
    a = []
    for _ in range(100):
        i = rng.integers(len(x), size=(100, len(x), 1))
        j = rng.integers(x.shape[1], size=(100, 1, x.shape[1]))
        a.extend(x[i, j].mean((1, 2)))
    return [x.mean(), *np.quantile(a, [0.025, 0.975])]


def run():
    rows = []
    diff = []
    counts = []
    oracle = []
    means = pd.read_csv(root / "predictive/decision_means.csv")
    for tag in ["natural", "paired", "conflict"]:
        data = np.load(root / f"compatibility/{tag}_truth.npz")
        y = data["y"][..., -1].astype(float)
        a = data["actions"].astype(float)
        if y.ndim == 2:
            y = y[:, None]
        n, p, k = y.shape
        assert a.shape == (n, k, 25, 2) and k == 32
        assert np.isin(y, [0, 1]).all()
        both = y.max(-1).min(-1)
        common = y.min(1).max(1)
        conflict = (both - common).astype(bool)
        unique = np.array([len(np.unique(x[:, :5], axis=0)) for x in a])
        counts.append(
            dict(
                panel=tag,
                min_unique_first_blocks=int(unique.min()),
                roots=n,
                both_reachable=int(both.sum()),
                common=int(common.sum()),
                disjoint=int(conflict.sum()),
                oracle_pose=y.max(2).mean(),
                oracle_shared=y.mean(1).max(1).mean(),
            )
        )
        score = {}
        for name in [
            "original",
            "joint",
            "interaction",
            "state",
            "shuffle",
            "pca",
            "pooled",
            "random",
        ]:
            scores = []
            for s in range(7540, 7544):
                d = root / "predictive"
                v = (
                    np.load(d / f"decision_{s}_101_original.npz")[tag + "_refit"]
                    if name == "original"
                    else np.load(d / f"compiled_{s}_{name}_scores.npz")[tag]
                )
                scores.append(v.reshape(y.shape))
            score[name] = np.stack(scores)
        medoid = -np.square(a - a.mean(1, keepdims=True)).sum((2, 3))
        score["nearest_mean"] = np.broadcast_to(medoid[None, :, None], (4, n, p, k))
        metrics = {}

        def pick(q):
            return np.take_along_axis(y[None], q.argmax(-1)[..., None], -1)[..., 0]

        for name, q in score.items():
            w = pick(q)
            if name in ("original", "joint", "state"):
                order = np.argsort(-q, axis=-1, kind="stable")
                ranked = np.take_along_axis(y[None], order, axis=-1)
                assert np.array_equal(ranked[..., 0], w)
                for j in [1, 2, 4, 8, 16, 32]:
                    hit = ranked[..., :j].max(-1)
                    oracle.append(
                        dict(
                            panel=tag,
                            method=name,
                            k=j,
                            pose=hit.mean(),
                            joint=hit.min(-1).mean(),
                        )
                    )
            metrics[name] = dict(pose=w.mean(-1), joint=w.min(-1))
            if name != "nearest_mean":
                ref = means[(means.method == name) & (means.panel == tag)].iloc[0]
                np.testing.assert_allclose(
                    [w.mean(), w.min(-1).mean()], [ref.success, ref.joint], atol=1e-8
                )
            if p == 2:
                metrics[name].update(
                    swapped=pick(q[:, :, ::-1]).mean(-1),
                    shared=pick(
                        np.broadcast_to(q.mean(2, keepdims=True), q.shape)
                    ).mean(-1),
                    conflict_joint=w.min(-1)[:, conflict],
                )
        # Exact probability, either a shared draw or independent draws for the two rows.
        rep = lambda x: np.broadcast_to(x, (4, n))
        metrics["uniform_shared"] = dict(
            pose=rep(y.mean((1, 2))), joint=rep(y.min(1).mean(-1))
        )
        metrics["uniform_independent"] = dict(
            pose=rep(y.mean((1, 2))), joint=rep(y.mean(-1).prod(1))
        )
        if p == 2:
            for name in ["uniform_shared", "uniform_independent"]:
                metrics[name]["conflict_joint"] = metrics[name]["joint"][:, conflict]
        for name, m in metrics.items():
            rows.append(
                dict(panel=tag, method=name, **{k: v.mean() for k, v in m.items()})
            )
        for base, m in metrics.items():
            if base == "joint":
                continue
            for key in ["pose", "joint"] + (["conflict_joint"] if p == 2 else []):
                x = metrics["joint"][key] - m[key]
                est, l, h = summarize(x)
                diff.append(
                    dict(
                        panel=tag, endpoint=key, comparator=base, delta=est, lo=l, hi=h
                    )
                )
        if p == 2:
            for key in ["swapped", "shared"]:
                x = metrics["joint"]["pose"] - metrics["joint"][key]
                for name, x0 in [
                    ("CPA", x),
                    (
                        "CPA_minus_original",
                        x - (metrics["original"]["pose"] - metrics["original"][key]),
                    ),
                ]:
                    est, l, h = summarize(x0)
                    diff.append(
                        dict(
                            panel=tag,
                            endpoint=name,
                            comparator=key,
                            delta=est,
                            lo=l,
                            hi=h,
                        )
                    )
        print(tag, counts[-1])
    for f, x in [
        ("shortlist", oracle),
        ("rates", rows),
        ("contrasts", diff),
        ("panels", counts),
    ]:
        pd.DataFrame(x).to_csv(D / f"{f}.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    run()
