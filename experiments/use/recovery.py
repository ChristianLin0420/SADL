"""Verify previously lost checkpoints and prepare observations for the rescue comparison."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from experiments.conditional.restart import restore
from .targets import ROOT, make

BANK = Path("../../mh_final_gate")


def prepare():
    seeds, data, _, _, digest = restore(BANK)
    frozen = json.loads((BANK / "BANK_FROZEN.json").read_text())
    assert len(seeds) == 68 and digest == frozen["bank_sha256"]
    eligible = [q for q in frozen["entries"] if q["eligible"]]
    meta = []
    rows = []
    out = []
    for s, d, e in zip(seeds, data, eligible):
        assert e["seed"] == s and e["initial_validation"]["object_r2"] >= 0.70
        assert all(
            q["object_r2"] < 0.70 and q["arm_r2"] >= 0.70
            for q in e["final_validations"]
        )
        radius = d["train"]["radius"]
        meta.append(
            dict(
                seed=s,
                initial=e["initial_validation"]["object_r2"],
                last=e["final_validations"][-1]["object_r2"],
                last_arm=e["final_validations"][-1]["arm_r2"],
                radius=radius,
            )
        )
        t, v = make(s, "joint", radius)
        rows.append(t)
        out.append(v)
    pd.DataFrame(meta).to_csv(ROOT / "bank.csv", index=False)
    pd.DataFrame(rows).to_csv(ROOT / "joint_40.csv", index=False)
    np.savez_compressed(
        ROOT / "joint_40.npz", **{k: np.stack([v[k] for v in out]) for k in out[0]}
    )
    print(digest, len(seeds), sum(y["active"] for y in rows))


if __name__ == "__main__":
    prepare()


def export_bank():
    """Export numerical weights without serializing Python objects."""
    from experiments.linear_dynamics.env import generate

    seeds, ds, state, adam, digest = restore(BANK)
    assert len(adam["param_groups"]) == 1
    rows = {key: v.cpu().numpy() for key, v in state.items()}
    for index, bufs in adam["state"].items():
        for key, v in bufs.items():
            rows[f"{index}_{key}"] = v.cpu().numpy()
    for seed, d in zip(seeds, ds):
        train = generate(seed, 32, 129, radius=d["train"]["radius"])
        assert all(
            np.array_equal(train[k], d["train"][k]) for k in ("observations", "actions")
        )
    np.savez_compressed(ROOT / "donors.npz", **rows)
    (ROOT / "donors.json").write_text(
        json.dumps(
            dict(
                group=adam["param_groups"][0],
                digest=digest,
                seeds=seeds,
                keys=list(state),
            ),
            indent=2,
        )
        + "\n"
    )


def portable_restore():
    import torch
    from experiments.linear_dynamics.env import generate

    info = json.loads((ROOT / "donors.json").read_text())
    bank = pd.read_csv(ROOT / "bank.csv", float_precision="round_trip")
    assert (
        info["seeds"] == bank.seed.tolist()
        and (bank.initial >= 0.7).all()
        and (bank["last"] < 0.7).all()
        and (bank.last_arm >= 0.7).all()
    )
    group = info["group"]
    group["betas"] = tuple(group["betas"])
    a = dict(np.load(ROOT / "donors.npz"))
    state = {k: torch.tensor(a[k]) for k in info["keys"]}
    adam = {
        "param_groups": [group],
        "state": {
            i: {
                k: torch.tensor(a[f"{i}_{k}"])
                for k in ("step", "exp_avg", "exp_avg_sq")
            }
            for i in group["params"]
        },
    }
    ds = [
        dict(train=generate(s, 32, 129, radius=r))
        for s, r in zip(info["seeds"], bank.radius)
    ]
    return info["seeds"], ds, state, adam, info["digest"]
