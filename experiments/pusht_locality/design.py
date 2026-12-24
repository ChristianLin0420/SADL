"""Freeze exclusions and the two interventions before fitting endpoints."""

from pathlib import Path
import math
import hashlib
import numpy as np
import torch
from experiments.pusht.design import problems
from experiments.pusht_replication.design import sources as prior_sources
from mh_peira_svreg import MHPEIRALoss
from .diagnose import OLD, OUT, read, digest, freeze, base, scenes


def sources():
    files = [
        "docs/mh_peira/Gate-2A3-proposal.md",
        "tests/test_pusht_locality.py",
        "experiments/pusht_replication/evaluate.py",
        "experiments/pusht_extension/measure.py",
    ]
    files += [
        "experiments/pusht_locality/" + f + ".py"
        for f in ("design", "train", "diagnose", "develop")
    ]
    return {**prior_sources(), **{p: digest(Path(p)) for p in files}}


def coefficient(arm, t):
    if t < 1 or arm not in ("W", "D"):
        raise ValueError("one-based W/D updates only")
    if arm == "W":
        return float(t <= 2509)
    if t <= 1506:
        return 1.0
    if t >= 3513:
        return 0.0
    return 0.5 * (1 + math.cos(math.pi * (t - 1506) / 2007))


def indices(n, seed, step):
    offsets = np.random.default_rng([71021, seed, step]).integers(3, 5, size=(n, 1))
    return 1 + (np.arange(7) + offsets) % 7


def pairs(z, idx):
    if z.ndim != 3 or z.shape[1] != 8 or idx.shape != (len(z), 7):
        raise ValueError("need eight frames and seven partners per clip")
    j = torch.as_tensor(idx, device=z.device)
    return torch.stack(
        [z[:, :7], z[torch.arange(len(z), device=z.device)[:, None], j]], 2
    ).flatten(0, 1)


class Within(MHPEIRALoss):
    def forward(self, z, **kwargs):
        return super().forward(pairs(z, self.idx), **kwargs)


def prepare():
    receipt = read(OUT / "diagnostic.json")
    assert (
        receipt["verified"] == 50
        and receipt["old"] == digest(OLD / "finals.json")
        and receipt["validation"] == digest(OUT / "validation.csv")
    )
    info = read(base.ROOT / "data.json")
    manifest = read(base.ROOT / "episodes.json")
    ids = manifest["splits"]
    lengths = np.array(info["lengths"])
    prev = read(OLD / "partition.json")
    assert prev["split"] == digest(base.ROOT / "episodes.json") and prev[
        "data"
    ] == digest(base.ROOT / "data.json")
    excluded = set(prev["excluded"] + prev["clips"] + [e for e, _ in prev["planning"]])
    pool = sorted(e for e in ids["test"] if e not in excluded and lengths[e] >= 40)
    assert len(pool) == 760
    chosen = np.random.default_rng(24832).choice(pool, 562, replace=False).tolist()
    assert not set(chosen) & (excluded | set(ids["train"] + ids["val"]))
    clips, planning = chosen[:512], sorted(chosen[512:])
    tasks = problems(lengths, planning, 50)
    assert sorted(e for e, _ in tasks) == planning
    planner = dict(
        manifest,
        splits=dict(
            train=ids["train"],
            val=sorted(set(ids["val"] + ids["test"]) - set(planning)),
            test=planning,
        ),
    )
    planner.pop("ratios", None)
    planner.pop("split_sha256", None)
    freeze(OUT / "planner_split.json", planner)
    freeze(OUT / "data.json", dict(test=tasks))
    grid = scenes()
    hashes = {k: hashlib.sha256(x[0].tobytes()).hexdigest() for k, x in grid.items()}
    freeze(OUT / "poses.json", {k: x[1].tolist() for k, x in grid.items()})
    freeze(
        OUT / "partition.json",
        dict(
            seed=24832,
            excluded=sorted(excluded),
            eligible=len(pool),
            clips=clips,
            planning=tasks,
            grid=hashes,
            poses=digest(OUT / "poses.json"),
            split=prev["split"],
            data=prev["data"],
            planner=digest(OUT / "planner_split.json"),
        ),
    )
    r = read(OLD / "ridges.json")["chosen"]
    assert r == {
        s + "_" + k: (0.001 if k != "orientation" else (1 if s == "H" else 100))
        for s in "HZ"
        for k in base.GROUPS
    }
    freeze(OUT / "ridges.json", dict(chosen=r, source=digest(OLD / "ridges.json")))
    print(len(pool), len(clips), len(tasks), hashes)


if __name__ == "__main__":
    prepare()
