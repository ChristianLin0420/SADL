"""Exploratory after scoring. Read-only use of training states to interpret retrieval."""

import gzip, json
import numpy as np
import pandas as pd
import h5py, hdf5plugin
from .analysis import OLD, OUT, save, read


def main():
    train = np.array(read(OLD / "split.json")["train"][:1024])
    with h5py.File(OLD / "cube_single_expert.h5", "r") as f:
        height = f["privileged_block_0_pos"][:, 2]
    output = []
    with gzip.open(OUT / "traces.jsonl.gz", "rt") as gz:
        for line in gz:
            ((key, d),) = json.loads(line).items()
            seed, arm, mode = key.split("_")
            if mode == "pure":
                continue
            for j, (v, neighbors) in enumerate(
                zip(d["rows"], d["witness"][0], strict=True)
            ):
                ep, t = np.divmod(neighbors, 36)
                ix = train[ep] * 201 + 5 * t
                assert v["episode"] not in train
                source, target = v["initial"][2], v["goal"][2]
                shift = 100 * (height[ix + 25] - height[ix])
                actual = 100 * (v["trace"][-1]["pos"][2] - target)
                output.append(
                    dict(
                        seed=int(seed),
                        task=j,
                        arm=arm,
                        policy=mode,
                        query_cm=100 * (target - source),
                        signed_end_cm=actual,
                        neighbor_cm=shift.mean(),
                        fraction_up=(shift > 0).mean(),
                        unique=len(set(ep)),
                        neighbors=" ".join(map(str, neighbors)),
                    )
                )
    rt = save("neighbors", output)
    assert len(rt) == 6000
    t = pd.read_csv(OUT / "planner.csv")
    assert (t[t.moved & ~t.lift].dz_cm < 0).all()
    print(
        "Near misses",
        t[(~t.moved) & (t.success == 0)][["key", "task", "seed"]].to_dict("records"),
    )
    t["group"] = np.where(t.lift, "lift", np.where(t.moved, "lower", "near"))
    a = t.merge(rt, on=["seed", "task", "arm", "policy"], validate="one_to_one")
    assert np.allclose(a.dz_cm, a.query_cm, atol=0.0001)
    save(
        "retrieval_summary",
        a.groupby(["group", "key"])[
            [
                "query_cm",
                "neighbor_cm",
                "fraction_up",
                "unique",
                "signed_end_cm",
                "vertical_cm",
                "success",
            ]
        ]
        .mean()
        .reset_index(),
    )
    save(
        "goal_results",
        t.groupby(["group", "task", "key"])[
            ["dz_cm", "success", "error_cm", "vertical_cm", "steps"]
        ]
        .mean()
        .reset_index(),
    )
    save(
        "seed_results",
        t[t.moved]
        .groupby(["seed", "key"])[["success", "error_cm", "vertical_cm", "steps"]]
        .mean()
        .reset_index(),
    )
    task = t[t.moved].pivot(index="seed", columns=["key", "task"], values="success")
    for k in ("PL", "GL", "PA"):
        d = task[k]
        print(k, "goals hit", sum(d.sum() > 0), "perfect", sum(d.sum() == 12))
    by_seed = []
    for k, b in [("PL", "PA"), ("PL", "PC"), ("GL", "PL"), ("GL", "GA")]:
        x = task[k] - task[b]
        for s, v in x.iterrows():
            by_seed.append(
                dict(
                    key=k + "-" + b,
                    seed=s,
                    change=v.mean(),
                    omitted=x.drop(s).values.mean(),
                    wins=sum(v > 0),
                    losses=sum(v < 0),
                )
            )
    save("downstream_pairs", by_seed)
    print(
        a[a.arm == "L"]
        .groupby(["group", "policy"])[
            [
                "query_cm",
                "neighbor_cm",
                "fraction_up",
                "signed_end_cm",
                "vertical_cm",
                "success",
            ]
        ]
        .mean()
        .round(3)
        .to_string()
    )
    print(
        "First queries identical across planners",
        rt.groupby(["seed", "task", "arm"]).neighbors.nunique().eq(1).mean(),
    )


if __name__ == "__main__":
    main()
