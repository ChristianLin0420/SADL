"""Offline paired evaluation. Do not select from certification or test outcomes."""

from .selection import *
import pandas as pd
from scipy.special import softmax

W = Path(sys.argv[1])
H = Path("docs/mh_peira/conditional/escape")
lock = select(W)
assert json.loads((W / "selection.json").read_text()) == lock
(H / "selection.json").write_text(json.dumps(lock, indent=2) + "\n")


def write(n, rows):
    d = pd.DataFrame(rows)
    d.to_csv(H / f"{n}.csv", index=False, float_format="%.10g")
    return d


def get(seed, k, split):
    return dict(np.load(W / "scores" / f"{seed}_{k}_{split}.npz"))


def chosen(y, s):
    return np.take_along_axis(y, s.argmax(-1)[..., None], -1)[..., 0].astype(float)


def expected(y, s):
    return (softmax(s.astype(float), axis=-1) * y).sum(-1)


def bootstrap(d):
    # (seed,root) matched draws. Keep both poses within each sampled scene.
    rng = np.random.default_rng(4714)
    n = d.shape[1]
    if not n:
        return dict(n=0, delta=np.nan, lo=np.nan, hi=np.nan, lower6=np.nan)
    res = []
    for j in range(20):
        i = rng.integers(0, 3, (500, 3, 1))
        r = rng.integers(n, size=(500, 1, n))
        res.append(d[i, r].mean((1, 2)))
    a = np.concatenate(res)
    return dict(
        n=n,
        delta=d.mean(),
        lo=np.quantile(a, 0.025),
        hi=np.quantile(a, 0.975),
        lower6=np.quantile(a, 0.05 / 6),
    )


def basic():
    d = write(
        "synthetic", pd.concat([pd.read_csv(W / f"synth{j}.csv") for j in (0, 1)])
    )
    assert len(d) == 5600
    write(
        "surfaces",
        d.groupby(["case", "method"])[
            [
                "paired",
                "native",
                "soft",
                "native_soft",
                "alignment",
                "regret",
                "lower",
                "gap",
                "rank",
            ]
        ]
        .mean()
        .reset_index(),
    )
    t = write(
        "trajectory", pd.concat([pd.read_csv(W / f"traj{j}.csv") for j in (0, 1)])
    )
    assert len(t) == 920
    r = []
    for k in (0, 1):
        for s in seeds:
            a = json.loads((W / "scores" / f"{s}_{k}.json").read_text())
            r.append(
                dict(
                    seed=s,
                    menu=labels[k],
                    **{i: v for i, v in a.items() if i not in ["payoff", "spectrum"]},
                    **dict(zip(["native", "paired", "swap"], a["payoff"])),
                )
            )
    write("directions", r)


def run(split):
    n = dict(val=256, cert=768, test=1024)[split]
    drows = []
    verify = []
    metrics = []
    intervals = []
    archive = {}
    pairing = []
    for k in (0, 1):
        cfg = lock[str(k)]
        a = labels[k]
        pack = [get(s, k, split) for s in seeds]
        for i, s in enumerate(seeds):
            z = pack[i]
            y = z["y"].astype(float)
            assert np.array_equal(y, pack[0]["y"])
            b = z["base"].astype(float)
            p = softmax(b, axis=1)
            grad = p * (y - (p * y).sum(1, keepdims=True))
            v = (grad * z["delta"]).sum(1)
            w = (grad * z["swapdelta"]).sum(1)
            gamma = json.loads((W / "scores" / f"{s}_{k}.json").read_text())["lower"]
            for label, vv in [
                ("native", v[:n]),
                ("paired", v[n:].reshape(-1, 2).mean(1)),
                ("contrast", ((v - w)[n:] / 2).reshape(-1, 2).mean(1)),
            ]:
                verify.append(
                    dict(
                        menu=a,
                        seed=s,
                        objective=label,
                        train=gamma,
                        derivative=vv.mean(),
                        n=len(vv),
                        stderr=vv.std(ddof=1) / np.sqrt(len(vv)),
                        lower3=vv.mean() - np.sqrt(np.log(60) / (2 * len(vv))),
                        lower18=vv.mean() - np.sqrt(np.log(360) / (2 * len(vv))),
                    )
                )
            for eta in [0.25, 1, 3]:
                key = name("cpa", eta)
                for domain, sl in [("native", slice(0, n)), ("paired", slice(n, None))]:
                    e = y[sl]
                    raw = z[key][sl]
                    init = b[sl]
                    lin = init + eta * z["delta"][sl]
                    opt = chosen(e, init)
                    win = (
                        (init.max(-1, keepdims=True) - init <= 2 * eta) & (e > 0)
                    ).any(1)
                    drows.append(
                        dict(
                            menu=a,
                            domain=domain,
                            seed=s,
                            step=eta,
                            linear_delta=(expected(e, lin) - expected(e, init)).mean(),
                            actual_delta=(expected(e, raw) - expected(e, init)).mean(),
                            scaled_delta=(
                                expected(e, z["scaled_" + str(eta)][sl])
                                - expected(e, init)
                            ).mean(),
                            greedy_delta=(chosen(e, raw) - opt).mean(),
                            changed=(raw.argmax(1) != init.argmax(1)).mean(),
                            max_linear_opportunity=((opt == 0) & win).mean(),
                            max_error=z["error_" + str(eta)][sl].max(),
                            mean_error=z["error_" + str(eta)][sl].mean(),
                            preservation=z["protected_error"].item() * eta,
                            cache_error=z["cache_error"].item(),
                        )
                    )
        for domain, sl in [("native", slice(0, n)), ("paired", slice(n, None))]:
            scores = {}
            y = pack[0]["y"][sl].astype(float)
            ref = y[:, 0]
            keys = {a: a for a in controls}
            keys.update({a: name(a, step) for a, step in cfg["step"].items()})
            keys.update(
                {
                    a: a
                    for a in [
                        "lin_cpa",
                        "eta_bound",
                        "cpa_1",
                        "swap",
                        "lin_ordinary",
                        "lin_shuffle",
                        "lin_avg",
                        "lin_mgda",
                        "lin_scorer",
                        "lin_unprotected",
                        "lin_random",
                    ]
                }
            )
            keys["best"] = cfg["best"]
            for arm, code in {**keys, "release": None, "oracle": None}.items():
                S = (
                    np.stack([d[code][sl] for d in pack])
                    if code
                    else np.stack([y if arm == "oracle" else y * 0] * 3)
                )
                assert np.isfinite(S).all()
                val = chosen(np.broadcast_to(y, S.shape), S)
                scores[arm] = val
                for j, seed in enumerate(seeds):
                    x = S[j]
                    hit = val[j]
                    idx = x.argmax(-1)
                    soft = expected(y, x) if code else hit
                    metrics.append(
                        dict(
                            menu=a,
                            domain=domain,
                            seed=seed,
                            method=arm,
                            code=code,
                            n=len(y),
                            success=hit.mean(),
                            soft=soft.mean(),
                            gained=(hit > ref).sum(),
                            lost=(hit < ref).sum(),
                            changed=(idx != 0).sum(),
                            regret=(y.max(1) - hit).mean(),
                            uniform=y.mean(),
                        )
                    )
                archive[f"{k}_{domain}_{arm}"] = S.argmax(2).astype("i1")
            archive[f"{k}_{domain}_labels"] = y.astype("i1")
            groups = {"all": np.ones(len(y), dtype=bool)}
            if domain == "native":
                groups["easy"] = pack[0]["easy"][sl]
                archive[f"{k}_easy"] = groups["easy"]
            else:
                r = y.reshape(-1, 2, 8)
                conflict = (r.max(2).min(1) > 0) & (r.min(1).max(1) == 0)
                groups["conflict"] = conflict.repeat(2)
                groups["shared"] = (r.min(1).max(1) > 0).repeat(2)
            for other in [
                "release",
                "best",
                "base",
                "ordinary",
                "mgda",
                "shuffle",
                "random",
                "scorer",
                "mse",
                "visible",
                "avg",
                "unprotected",
            ]:
                for group, mask in groups.items():
                    if group != "all" and other not in ["release", "best", "base"]:
                        continue
                    dif = (scores["cpa"] - scores[other])[:, mask]
                    if domain == "paired":
                        dif = dif.reshape(3, -1, 2).mean(2)
                    if split == "test":
                        intervals.append(
                            dict(
                                menu=a,
                                domain=domain,
                                vs=other,
                                group=group,
                                **bootstrap(dif),
                            )
                        )
        if split == "test":
            p = pack[0]
            c = cfg["primary"]
            for s, z in zip(seeds, pack):
                for group, sl in [
                    ("native", slice(None, n)),
                    ("paired", slice(n, None)),
                ]:
                    y = z["y"][sl].astype(float)
                    for method, key in [
                        ("cpa", c),
                        ("best", cfg["best"]),
                        ("base", "base"),
                    ]:
                        scores = z[key][sl]
                        idx = scores.argmax(1)
                        delta = scores.max(1) - scores[:, 0]
                        rew = chosen(y, scores) - y[:, 0]
                        for q, ix in enumerate(np.array_split(np.argsort(delta), 5)):
                            pairing.append(
                                dict(
                                    menu=a,
                                    seed=s,
                                    domain=group,
                                    arm=method,
                                    bin=q + 1,
                                    margin=delta[ix].mean(),
                                    observed=rew[ix].mean(),
                                    gained=(rew[ix] > 0).sum(),
                                    lost=(rew[ix] < 0).sum(),
                                )
                            )
    write(split + "_derivatives", verify)
    write(split + "_steps", drows)
    frame = write(split + "_scores", metrics)
    write(
        split + "_means",
        frame.groupby(["menu", "domain", "method"])[
            ["success", "soft", "gained", "lost", "changed", "regret", "uniform"]
        ]
        .mean()
        .reset_index(),
    )
    if split == "test":
        write("intervals", intervals)
        write("calibration", pairing)
        np.savez_compressed(H / "decisions.npz", **archive)


if __name__ == "__main__":
    basic()
    for split in sys.argv[2:]:
        run(split)
