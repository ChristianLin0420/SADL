"""All assignment, policy, CEM and external readout statistics grouped by root."""

import numpy as np, pandas as pd, os
from pathlib import Path
from scipy.stats import beta
from evaluate import B, O

marks = [0, 2, 5, 10, 20, 40, 60, 80, 100]


def factor(x):
    return np.concatenate([x[..., :4], np.sin(x[..., 4:5]), np.cos(x[..., 4:5])], -1)


def conflict(x):
    return x.any(1).all() and not x.all(0).any()


def aggregate():
    records = []
    physical = []
    history = []
    patch = []
    projection = []
    cem = []
    for j in range(3):
        d = np.load(B / f"decoder{9501+j}_100.npz")
        for start in range(0, 256, 16):
            with np.load(B / f"tap{j}_{start}.npz") as f:
                t = {k: f[k] for k in f.files}
            ids = t["ids"]
            for i in np.unique(ids):
                with np.load(B / f"root{i}.npz") as f:
                    h = f["hits"]
                    H = h > 0
                    ix = f["idx"]
                    n = len(ix)
                    p = np.arange(n)
                    c = f["commands"]
                    assert (c[:, :, :5] == c[0, :, :5]).all() and np.array_equal(
                        f["plan"], c[p, ix]
                    )
                    assert np.unique(c[0, :, :5].reshape(16, -1), axis=0).shape[0] == 16
                    x = f["x"]
                    truth = factor(f["states"].reshape(n, 16, 5, 7))
                    contacts = f["contacts"].reshape(n, 16, 25)
                    end = f["actual"]
                    pred = f["pred"]
                    z = pred[:, :, 0]
                    scores = f["cost"]
                    elite = f["elite"]
                    pool = f["pool"]
                    mu = f["mu"]
                    assert np.allclose(
                        np.take_along_axis(pool, elite[..., None, None], 2).mean(2),
                        mu,
                        atol=1e-5,
                    )
                    assert np.allclose(
                        mu[:, -1].reshape(n, 25, 2) * f["std"] + f["mean"],
                        f["plan"],
                        atol=1e-6,
                    )
                    for k in range(n):
                        for a, l in enumerate([1, 15, 30]):
                            cem.append(
                                dict(
                                    root=i,
                                    pose=k,
                                    iteration=l,
                                    minimum=scores[k, a].min(),
                                    elite_mean=scores[k, a, elite[k, a]].mean(),
                                    spread=pool[k, a].std(0).mean(),
                                    mean_to_return=np.linalg.norm(mu[k, a] - mu[k, -1]),
                                    first_to_return=np.linalg.norm(
                                        mu[k, a, 0] - mu[k, -1, 0]
                                    ),
                                )
                            )
                    common = np.nan
                    if conflict(H):
                        q = np.load(B / f"common{i}.npz")
                        common = int(conflict(q["hits"] > 0))
                    for k in range(n):
                        records.append(
                            dict(
                                root=i,
                                seed=9501 + j,
                                pose=k,
                                episode=int(f["ep"]),
                                frame=int(f["key"]),
                                rejected=int(f["retry"]),
                                factor=(
                                    "natural"
                                    if n == 1
                                    else ("translation" if i % 2 else "rotation")
                                ),
                                host=int(ix[k]),
                                hit=int(h[k, ix[k]]),
                                winning=int(H[k].sum()),
                                conflict=int(conflict(H)),
                                same_queue=common,
                                contact=int(contacts[k, ix[k]].any()),
                                max_abs=abs(c[k, :, :5]).max(),
                                separation=np.linalg.norm(z[0, 0] - z[-1, 0]),
                            )
                        )
                    delta = (end - z) @ d["W"]
                    for key in ["obj", "arm"]:
                        U = d[key]
                        for control, V in [
                            ("real", U),
                            (
                                "random",
                                np.linalg.qr(
                                    np.random.default_rng(733 + j).normal(size=U.shape)
                                )[0],
                            ),
                        ]:
                            projection.append(
                                dict(
                                    root=i,
                                    axis=key,
                                    basis=control,
                                    fraction=np.square(delta @ V).sum()
                                    / np.square(delta).sum(),
                                )
                            )
                    if n == 2:
                        for key in ["obj", "arm"]:
                            for which in range(2):
                                costs = t[key][ids[ids >= 256] == i, :, which]
                                choice = costs.argmin(1)
                                patch.append(
                                    dict(
                                        root=i,
                                        key=key,
                                        random=which,
                                        conflict=int(conflict(H)),
                                        switch=(
                                            choice != t["cost100"][ids == i].argmin(1)
                                        ).mean(),
                                        success=H[p, choice].mean(),
                                    )
                                )
                    for step in marks:
                        costs = t[f"cost{step}"][ids == i]
                        pick = costs.argmin(1)
                        history.append(
                            dict(
                                root=i,
                                seed=9501 + j,
                                step=step,
                                conflict=int(conflict(H)),
                                success=H[p, pick].mean(),
                                disagree=int(pick[0] != pick[-1]),
                                regret=H.any(1).mean() - H[p, pick].mean(),
                            )
                        )
                        decoded = t[f"decoded{step}"][ids == i]
                        for l in [1, 3, 5]:
                            obs = truth[:, :, l - 1]
                            est = decoded[:, :, l]
                            for key, zs in [
                                ("arm", slice(0, 2)),
                                ("block", slice(2, 4)),
                                ("circle", slice(4, 6)),
                            ]:
                                A = obs[:, :, zs]
                                D = est[:, :, zs]
                                a = A - A.mean(1, keepdims=True)
                                b = D - D.mean(1, keepdims=True)
                                for kind, U, V in [
                                    ("action", a, b),
                                    (
                                        "motion",
                                        A - factor(x)[:, None, zs],
                                        D - decoded[:, :, 0, zs],
                                    ),
                                    (
                                        "pose",
                                        A.mean(1, keepdims=True),
                                        D.mean(1, keepdims=True),
                                    ),
                                    ("interaction", a, b),
                                ]:
                                    if kind in ["pose", "interaction"]:
                                        if n != 2:
                                            continue
                                        U = np.diff(U, axis=0)
                                        V = np.diff(V, axis=0)
                                    # Beyond block one, the queues on the two poses may differ.
                                    physical.append(
                                        (
                                            i,
                                            step,
                                            l,
                                            key,
                                            kind,
                                            np.sum((U - V) ** 2),
                                            np.sum(U**2),
                                            np.sum(U * V),
                                            np.sum(V**2),
                                            np.any(contacts[:, :, : 5 * l]),
                                            np.linalg.norm(U - V, axis=-1).mean(),
                                        )
                                    )
    r = pd.DataFrame(records)
    assert r.shape[0] == 768 and len(set(r.episode) - {-1}) == 256
    for name, a in [
        ("roots", r),
        ("patch", patch),
        ("history", history),
        ("projection", projection),
        ("cem", cem),
    ]:
        pd.DataFrame(a).to_csv(O / f"{name}.csv", index=False)
    m = pd.DataFrame(
        physical,
        columns="root step horizon axis effect err energy dot estimated contact mae".split(),
    )
    m.to_csv(O / "motion.csv.gz", index=False)
    m["source"] = np.where(m.root < 256, "natural", "paired")
    for col in [[], ["contact"]]:
        g = m.groupby(["source", "step", "horizon", "axis", "effect"] + col)
        s = g[["err", "energy", "dot", "estimated"]].sum()
        s["r2"] = 1 - s.err / s.energy.where(s.energy > 1e-12)
        s["cosine"] = s["dot"] / np.sqrt(s.energy.where(s.energy > 1e-12) * s.estimated)
        s["mae"] = g.mae.mean()
        s["n"] = g.size()
        s.to_csv(O / ("motion_contact.csv" if col else "motion.csv"))


def summary():
    frames = pd.concat([pd.read_csv(O / f"choices{j}.csv") for j in range(3)])
    r = pd.read_csv(O / "roots.csv")
    frames = frames.merge(
        r[["root", "pose", "conflict"]], on=["root", "pose"], validate="many_to_one"
    )
    outs = []
    for (method, tr, source), d in frames.groupby(["method", "train", "source"]):
        a = d[d.conflict == 1]
        wins = ((d.success > d["first"])).sum()
        loss = ((d.success < d["first"])).sum()
        n = len(d)

        def cp(w, l, n):
            return (beta.ppf(0.05 / 4, w, n - w + 1) if w else 0) - (
                beta.ppf(1 - 0.05 / 4, l + 1, n - l) if l < n else 1
            )

        outs.append(
            dict(
                method=method,
                train=tr,
                source=source,
                n=n,
                wins=wins,
                losses=loss,
                success=d.success.mean(),
                delta=(wins - loss) / n,
                lower_host=(
                    cp(wins, loss, n)
                    if source == "natural" and not tr and method == "extended"
                    else np.nan
                ),
                conflict=a.success.mean(),
                positive=(d.margin.dropna() > 0).mean(),
                changed=(d.host != d.choice).mean(),
            )
        )
    pd.DataFrame(outs).to_csv(O / "summary.csv", index=False)


if __name__ == "__main__":
    aggregate()
    summary()
