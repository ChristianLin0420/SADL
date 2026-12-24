"""CPU-only replay. Fixed paired seed and source draws, 15 simultaneous contrasts."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from experiments.cpa_decision.tasks import distances

D = Path("docs/mh_peira/conditional/timing")
SEEDS = range(7400, 7410)
ARMS = "A HE HL HC SE SL CE CL CS".split()


def read(f):
    return json.loads((D / f).read_text())


def export(name, data, groups=None):
    x = pd.DataFrame(data)
    if groups:
        x = x.groupby(groups).mean(numeric_only=True).reset_index()
    x.to_csv(D / (name + ".csv"), index=False)
    return x


def observations():
    curves = []
    doses = []
    pulses = []
    masks = []
    heads = []
    for s in SEEDS:
        for a in ARMS + ["actions", "rgb"]:
            d = read(f"{s}_{a}_head.json")
            heads.append(
                dict(
                    seed=s,
                    arm=a,
                    loss=d["loss"][-1],
                    threshold=d.get("threshold"),
                    **{k: v for k, v in d.items() if k.startswith("paired_")},
                )
            )
        for name, m in read(f"{s}_mask.json").items():
            if name != "order":
                masks.append(
                    dict(
                        seed=s, method=name, **{k: v for k, v in m.items() if k != "M"}
                    )
                )
        for i in (256, 2304):
            for label, seq in read(f"pulse_{s}_{i}.json").items():
                for row in seq:
                    for view in ("Z", "H"):
                        z = row[view]
                        pulses.append(
                            dict(
                                seed=s,
                                launch=i,
                                offset=row["step"] - i,
                                arm=label,
                                view=view,
                                pusher=np.mean(z["r2"][:2]),
                                block=np.mean(z["r2"][2:4]),
                                rotation=np.mean(z["r2"][4:]),
                                rank=z["rank"],
                                motion=z["motion_auc"],
                            )
                        )
        for a in ARMS:
            info = read(f"{s}_{a}.json")
            assert len(info["curve"]) == 10
            for h in info["loss"]:
                doses.append(dict(seed=s, arm=a, **h))
            for r in info["curve"]:
                for view in ("Z", "H"):
                    z = r[view]
                    proxy = r["drift"]
                    for i, k in enumerate(("agent", "block", "rotation")):
                        curves.append(
                            dict(
                                seed=s,
                                arm=a,
                                step=r["step"],
                                view=view,
                                factor=k,
                                error=np.mean(z[k]["error"]),
                                raw=z[k]["raw"],
                                relative=z[k]["normalized"],
                                r2=np.mean(z["r2"][2 * i : 2 * i + 2]),
                                rank=z["rank"],
                                motion=z["motion_auc"],
                                weak=min(proxy.get("contrast", [np.nan])),
                                leak=proxy.get("leak", np.nan),
                            )
                        )
    for name, d in zip(
        ["curves", "dose", "pulses", "masks", "heads", "ranking"],
        [curves, doses, pulses, masks, heads, read("ranking.json")],
    ):
        export(name, d)


def replay():
    y = np.load(D / "endpoints.npz")
    obs = y["outcomes"]
    assert obs.shape == (768, 64, 10)
    d = distances(obs, y["goal"][:, None])
    np.testing.assert_array_equal(
        obs[..., 9], (d[..., 0] < 20) & (d[..., 1] < np.pi / 9)
    )
    big = distances(y["initial"], y["goal"])[:, 3] >= 20
    table = np.load(D / "choices.npz")
    assert len(set(table["episode"])) == 768
    c = dict(zip(map(tuple, table["columns"]), table["choices"].astype(int)))
    assert np.array_equal(c["HC", "switch"], c["HC", "fixed"])
    ids = np.arange(768)
    parts = {
        "fresh": ids < 512,
        "replication": ids >= 512,
        "large": big & (ids < 512),
        "small": ~big & (ids < 512),
    }
    rows = []
    out = {}
    for (a, k), u in c.items():
        rand = k.endswith("random")
        assert u.shape == (10, 768) and ((u >= 32) == rand).all() and u.max() < 64
        sl = slice(32, None) if rand else slice(32)
        chosen = obs[ids, u]
        dist = d[ids, u]
        success = chosen[:, :, 9]
        out[a, k] = success
        m = dict(
            success=success,
            block=dist[:, :, 3],
            pusher=dist[:, :, 2],
            angle=dist[:, :, 1],
            regret=dist[:, :, 3] - d[:, sl, 3].min(1),
            pose=(dist[:, :, 3] < 20) & (dist[:, :, 1] < np.pi / 9),
            travel=chosen[:, :, 7],
            idle=u % 32 == 0,
            contact=chosen[:, :, 8],
        )
        for group, mask in parts.items():
            possible = obs[mask, sl, 9].max(1).mean()
            avg = {key: v[:, mask].mean(1) for key, v in m.items()}
            for j, s in enumerate(SEEDS):
                rows.append(
                    dict(
                        seed=s,
                        arm=a,
                        rule=k,
                        split=group,
                        starts=int(mask.sum()),
                        coverage=possible,
                        **{key: v[j] for key, v in avg.items()},
                    )
                )
    per = export("seeds", rows)
    export("summary", per.drop(columns="seed"), ["arm", "rule", "split"])
    rows = []
    for (a, k), v in out.items():
        for group, mask in parts.items():
            delta = (out["CE", "switch"] - v)[:, mask]
            rows.append(
                dict(
                    against=a,
                    rule=k,
                    split=group,
                    delta=delta.mean(),
                    win=int((delta > 0).sum()),
                    loss=int((delta < 0).sum()),
                    tie=int((delta == 0).sum()),
                    different=int(
                        (c["CE", "switch"][:, mask] != c[a, k][:, mask]).sum()
                    ),
                )
            )
    export("pairs", rows)
    return out, big[:512]


def infer(out, big):
    success = lambda a: out[a, "switch"][:, :512]
    dif = lambda a: success("CE") - success(a)
    matrices = {a: ("all", dif(a)) for a in ["CL", "SE", "HC", "HE", "CS"]}
    for u, v in [("SE", "SL"), ("HE", "HL")]:
        matrices["interaction_" + u] = ("all", dif("CL") - success(u) + success(v))

    def error(a, factor):
        return np.array(
            [read(f"{s}_{a}.json")["curve"][-1]["Z"][factor]["error"] for s in SEEDS]
        )

    for a in ["CL", "HC"]:
        for k in ["rotation", "agent"]:
            matrices[k + "_" + a] = (k, error(a, k) - error("CE", k))
        matrices["small_" + a] = ("small", dif(a))
    for a in ["SE", "HC"]:
        matrices["large_" + a] = ("large", dif(a))
    assert len(matrices) == 15
    rng = np.random.default_rng(819232)

    def draws(n):
        return rng.multinomial(n, np.ones(n) / n, size=10000) / n

    sw = draws(10)
    tw = draws(512)
    weights = dict(all=tw, agent=draws(24), rotation=draws(24))
    for key, mask in [("large", big), ("small", ~big)]:
        x = tw * mask
        weights[key] = x / x.sum(1, keepdims=True)
    res = []
    per = []
    bs = []
    for key, (group, x) in matrices.items():
        mask = big if group == "large" else ~big if group == "small" else slice(None)
        raw = x[:, mask].mean(1)
        mu = raw.mean()
        per.extend(
            [
                dict(contrast=key, seed=s, delta=v, leave_out=(10 * mu - v) / 9)
                for s, v in zip(SEEDS, raw)
            ]
        )
        sample = np.einsum("ij,ij->i", sw @ x, weights[group])
        bs.append(sample - mu)
        half = t.ppf(0.975, 9) * raw.std(ddof=1) / np.sqrt(10)
        res.append(
            dict(
                contrast=key,
                mean=mu,
                seed_low=mu - half,
                seed_high=mu + half,
                loso_min=(10 * mu - raw.max()) / 9,
                loso_max=(10 * mu - raw.min()) / 9,
                positive=int((raw > 0).sum()),
            )
        )
    bs = np.array(bs)
    sd = bs.std(1, ddof=1)
    z = np.quantile(np.max(abs(bs) / np.maximum(sd[:, None], 1e-12), axis=0), 0.95)
    for r, s in zip(res, sd):
        r.update(se=s, critical=z, low=r["mean"] - s * z, high=r["mean"] + s * z)
    export("contrasts", res)
    export("paired_seeds", per)
    print(pd.DataFrame(res)[["contrast", "mean", "low", "high"]].to_string(index=False))


def main():
    gpu = [read(k + "_gpu.json") for k in ("pilot", "bank", "train", "check", "score")]
    assert {x["physical_gpu"] for x in gpu} == {0} and len(
        {x["cuda_uuid"] for x in gpu}
    ) == 1
    if (D / "second_gpu.json").exists():
        other = read("second_gpu.json")
        assert other["physical_gpu"] == 1 and other["cuda_uuid"] != gpu[0]["cuda_uuid"]
        assert all(other[k] == gpu[0][k] for k in ("device", "torch", "python"))
        for s in range(7406, 7410):
            assert read(f"device_{s}.json")["cuda_uuid"] == other["cuda_uuid"]
    observations()
    infer(*replay())


if __name__ == "__main__":
    main()
