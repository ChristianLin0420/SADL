"""Regenerate all comparison tables from the raw backup, never selecting on test."""

from .select import *
import pandas as pd

W = Path(sys.argv[1])
H = Path("docs/mh_peira/conditional/return")


def write(name, rows):
    d = pd.DataFrame(rows)
    d.to_csv(H / (name + ".csv"), index=False, float_format="%.8g")
    return d


def stack(p, k):
    return np.stack([np.load(W / p.format(s))[k] for s in seeds])


def runs(a, k):
    return stack("runs/{}_" + a + ".npz", k)


def cat(p, k):
    return np.concatenate([np.load(W / p.format(j))[k] for j in range(2)])


def test(s, q):
    # [seed,root,pose,candidate], all share the same members
    e = s - q
    A = np.ptp(e.mean(2), axis=-1)
    B = np.ptp(e[:, :, 0] - e[:, :, 1], axis=-1) / 2
    reg = q.max(-1) - val(q, s.argmax(-1))
    assert (reg.max(-1) < A + B + 1e-5).all()
    bias = np.linspace(-1, 1, s.shape[-1])
    np.testing.assert_allclose(
        np.ptp((e + bias)[:, :, 0] - (e + bias)[:, :, 1], axis=-1) / 2, B, atol=0.0001
    )

    def d(x):
        return x[..., None] - x[..., None, :]

    v = d(s[:, :, 0] - s[:, :, 1])
    w = d(q[:, :, 0] - q[:, :, 1])
    rev = (d(q[:, :, 0]) > 0) & (d(q[:, :, 1]) < 0)
    loss = np.where(v <= 0, w.clip(min=0) / 2, 0).max((-1, -2))
    assert (loss < B + 1e-5).all()

    def calc(mask):
        return (((v > 0) + 0.5 * (v == 0)) * mask).sum((1, 2, 3)) / mask.sum(
            (1, 2, 3)
        ).clip(1)

    return dict(
        A=A.mean(1),
        B=B.mean(1),
        within=(B <= 0.55).mean(1),
        assignment=calc(w > 0),
        reversal=calc(rev),
        assign_loss=loss.mean(1),
        regret=reg.mean((1, 2)),
        value=val(q, s.argmax(-1)).mean((1, 2)),
        bias_value=val(q, (s + bias).argmax(-1)).mean((1, 2)),
    )


lock = select(W)
assert lock == json.loads((W / "select.json").read_text())
(H / "selection.json").write_text(json.dumps(lock, indent=2) + "\n")
arms = list(lock["native"]["decision"])
q = cat("pair{}.npz", "y").astype(float).reshape(-1, 2, 16)


def masks(q):
    a, b = q.transpose(1, 0, 2) > 0
    shared = (a & b).any(1)
    conf = a.any(1) & b.any(1) & ~shared
    return dict(
        conflict=conf,
        shared=shared,
        reversal=(a & ~b).any(1) & (b & ~a).any(1),
        one=a.any(1) ^ b.any(1),
        none=~(a | b).any(1),
    )


write(
    "support",
    [
        dict(
            split=k,
            n=len(v),
            **{j: i.sum() for j, i in masks(v).items()},
            ceiling=v.max(-1).mean(),
            own_ceiling=own(v.reshape(1, -1, 16)).max(-1).mean(),
            ref=np.mean(v[:, [0, 1], [0, 8]]),
        )
        for k, v in zip(["train", "selection", "shift"], np.split(q, [512, 768]))
    ],
)
Q = np.broadcast_to(q[768:], (3, 256, 2, 16))
truth = stack("real{}.npz", "y").astype(float)
off = stack("native{}.npz", "official")
assert len(set(np.load(W / "index.npy")[300:, 0])) == 512
assert not set(np.load(W / "index.npy")[300:, 0]) & set(
    np.load(W / "index.npy")[:300, 0]
)
write(
    "replay",
    [
        dict(
            seed=s,
            official=off[i].sum(),
            replay=truth[i, :300, 0].sum(),
            disagree=(truth[i, :300, 0] != off[i]).sum(),
        )
        for i, s in enumerate(seeds)
    ],
)


def per(arr, arm, **kw):
    return [
        dict(method=arm, seed=s, **kw, **{k: v[i] for k, v in arr.items()})
        for i, s in enumerate(seeds)
    ]


def diagnostics():
    cheap = []
    for j in range(2):
        d = np.load(W / f"cheap{j}.npz")
        for a in d.files:
            if a == "q":
                continue
            for name, t in [
                ("development", slice(0, 256)),
                ("previous", slice(256, None)),
            ]:
                x = d[a][:, t]
                cheap += per(
                    test(x, np.broadcast_to(d["q"][t], x.shape)), a, split=name
                )
    write("archive", cheap)
    d = pd.concat([pd.read_csv(W / f"synthetic{g}.csv") for g in (0, 1)])
    assert len(d) == 896
    d.loc[d["case"] == "shared", ["rev", "assign"]] = np.nan
    write("synthetic", d)
    write(
        "surfaces",
        d.groupby(["case", "method"])
        .mean(numeric_only=True)
        .drop(columns=["width", "seed"])
        .reset_index(),
    )


def interval(x):
    rng = np.random.default_rng(9403)
    n = x.shape[1]
    # Paired, crossed resampling across initializations and roots.
    a = rng.integers(3, size=(10000, 3))
    b = rng.integers(n, size=(10000, n))
    vals = x[a[:, :, None], b[:, None, :]].mean((1, 2))
    return dict(
        delta=x.mean(),
        lo=np.quantile(vals, 0.025),
        hi=np.quantile(vals, 0.975),
        lower3=np.quantile(vals, 0.05 / 3),
        roots=n,
    )


def run():
    rows = []
    diag = []
    best = {}
    choices = {}
    bundled = dict(q=q, truth=truth, official=off, index=np.load(W / "index.npy"))
    for a in arms:
        s = runs(a, "paireds")[:, 512:].reshape(Q.shape)
        stats = test(s, Q)
        log = runs(a, "log")
        stats.update(
            multiplier=log[:, -1, -1],
            seconds=runs(a, "seconds"),
            mse=runs(a, "pairederr")[:, 512:].mean((1, 2)),
            center=runs(a, "pairedcenter")[:, 512:].mean((1, 2)),
        )
        diag += per(stats, a)
        bundled[a + "_s"] = s
        bundled[a + "_r"] = runs(a, "reals")
        bundled[a + "_log"] = log
    for dom, tgt in [
        ("paired", own(Q.reshape(3, -1, 16))),
        ("native", truth[:, 300:]),
        ("audit", truth[:, :300]),
    ]:
        ref = tgt[..., 0]
        native = dom != "paired"
        for a in ["release", "oracle"] + arms + ["direct_cpa", "direct_setloss"]:
            direct = a.startswith("direct_")
            if a in ["release", "oracle"]:
                s = tgt if a == "oracle" else np.zeros_like(tgt)
            elif direct:
                z = stack("direct_{}_" + a[7:] + ".npz", "real" if native else "paired")
                s = (
                    z[:, :300]
                    if dom == "audit"
                    else z[:, 300:] if native else z[:, 512:]
                )
            else:
                s = (
                    bundled[a + "_r"][:, :300]
                    if dom == "audit"
                    else (
                        bundled[a + "_r"][:, 300:]
                        if native
                        else own(bundled[a + "_s"].reshape(3, -1, 16))
                    )
                )
            for k in ["raw", "selected"]:
                m = 0
                if k == "selected" and a in arms:
                    m = lock["native" if native else "paired"]["decision"][a]["margin"]
                ix = choose(s, m)
                y = val(tgt, ix)
                choices[dom, k, a] = y
                if direct:
                    bundled[a + dom] = ix
                for i, seed in enumerate(seeds):
                    rows.append(
                        dict(
                            domain=dom,
                            mode=k,
                            method=a,
                            seed=seed,
                            margin=m,
                            n=len(y[i]),
                            wins=y[i].sum(),
                            success=y[i].mean(),
                            switched=(ix[i] > 0).sum(),
                            gain=(y[i] > ref[i]).sum(),
                            lost=(y[i] < ref[i]).sum(),
                            regret=(tgt[i].max(1) - y[i]).mean(),
                        )
                    )
    write("mechanism", diag)
    d = write("scores", rows)
    write(
        "summary",
        d.groupby(["domain", "mode", "method"])
        .agg(
            dict(
                wins="sum",
                n="sum",
                success="mean",
                switched="sum",
                gain="sum",
                lost="sum",
                regret="mean",
            )
        )
        .reset_index(),
    )
    diffs = []
    for dom in ["paired", "native"]:
        m = lock[dom]["best"]
        for k in ["raw", "selected"]:
            y = lambda a: choices[dom, k, a]
            for a in [
                "release",
                m,
                "frozen",
                "prior",
                "rank",
                "common",
                "action",
                "shuffle",
            ]:
                x = y("cpa") - y(a)

                def entry(label, x):
                    diffs.append(
                        dict(domain=dom, mode=k, vs=a, subset=label, **interval(x))
                    )

                if dom == "paired":
                    v = x.reshape(3, -1, 2).mean(2)
                    entry("all", v)
                    for label, mask in masks(Q[0]).items():
                        if mask.any():
                            entry(label, v[:, mask])
                else:
                    entry("all", x)
                    entry("unanimous_ref", x[:, y("release").min(0) == 1])
    write("intervals", diffs)
    np.savez_compressed(H / "decisions.npz", **bundled)


if __name__ == "__main__":
    diagnostics()
    run()
