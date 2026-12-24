"""All data selection uses identifiers and lengths, never outcomes."""

import hashlib
from pathlib import Path
import numpy as np
import torch
from experiments.pusht.data import ROOT, DATA
from experiments.pusht.design import problems, freeze, read, digest
from experiments.pusht_extension import stimuli
from mh_peira_svreg import MHPEIRALoss

OUT = ROOT.parent / "gate2ar"
SEEDS = tuple(range(4100, 4110))
ARMS = ("A", "E", "S", "B", "C")
RIDGES = (0.001, 1.0, 100.0)
DEV = 4099


def permutation(ids, seed, step, steps=7):
    ids = np.asarray(ids)
    rng = np.random.default_rng([91727, seed, step])
    if 2 * np.unique(ids, return_counts=True)[1].max() > len(ids):
        raise ValueError("cannot derange episodes")
    cols = []
    for _ in range(steps):
        for attempt in range(100):
            ix = rng.permutation(len(ids))
            if not (ids[ix] == ids).any():
                break
        else:
            # Guaranteed feasible for any episode count <= half the batch.
            order = np.argsort(ids, kind="stable")
            ix = np.empty_like(order)
            ix[order] = np.roll(order, len(ids) // 2)
        if (ids[ix] == ids).any():
            raise RuntimeError("same episode")
        cols.append(ix)
    return np.stack(cols, axis=1)


def views(z, perm):
    if perm.shape != (len(z), z.size(1) - 1):
        raise ValueError("wrong index shape")
    t = torch.arange(1, z.size(1), device=z.device)
    future = z[torch.as_tensor(perm, device=z.device), t]
    return torch.stack([z[:, :-1], future], 2).flatten(0, 1)


class Shuffled(MHPEIRALoss):
    def forward(self, z, **kwargs):
        return super().forward(views(z, self.perm), **kwargs)


def new_poses(factor):
    for path in stimuli.poses(factor):
        x = path.copy()
        axis = np.flatnonzero(np.ptp(x, axis=0))[0] % 2
        fixed = 1 - axis
        col = fixed + (2 if factor == "block" else 0)
        x[:, col] += 9 if path[0, col] < 256 else -9
        x[:, axis + (2 if factor == "agent" else 0)] += 13
        yield x


def scenes():
    old = stimuli.poses
    try:
        fresh = {k: list(new_poses(k)) for k in ("agent", "block")}
        stimuli.poses = lambda key: fresh[key]
        return stimuli.scenes()
    finally:
        stimuli.poses = old


def prepare():
    OUT.mkdir(exist_ok=True)
    manifest = read(ROOT / "episodes.json")
    ids = manifest["splits"]
    info = read(ROOT / "data.json")
    assert (
        DATA.stat().st_mtime_ns == info["modified"]
        and digest(ROOT / "episodes.json") == info["episodes"]
    )
    lengths = np.asarray(info["lengths"])
    previous = read("docs/mh_peira/pusht_evidence/diagnostics_original_inputs.json")[
        "episodes"
    ]
    assert len(previous) == 512
    excluded = set(previous) | {int(e) for e, _ in info["test"]}
    assert excluded <= set(ids["test"])
    pool = sorted(e for e in ids["test"] if e not in excluded and lengths[e] >= 40)
    chosen = np.random.default_rng(24831).choice(pool, 562, replace=False).tolist()
    clips, planning = chosen[:512], sorted(chosen[512:])
    assert not set(chosen) & (excluded | set(ids["train"]) | set(ids["val"]))
    tasks = problems(lengths, planning, 50)
    # Evaluator-only partition. Move all unused test episodes into the ignored val bucket.
    # The actual validation bank, training split and action scaling are unchanged.
    planner = dict(
        manifest,
        splits=dict(
            train=ids["train"],
            val=sorted(set(ids["val"] + ids["test"]) - set(planning)),
            test=planning,
        ),
    )
    planner.pop("split_sha256", None)
    planner.pop("ratios", None)
    freeze(OUT / "planner_split.json", planner)
    freeze(OUT / "data.json", dict(test=tasks))
    link = OUT / "original_data.json"
    if not link.exists():
        link.symlink_to(ROOT / "data.json")
    grid = scenes()
    hashes = {k: hashlib.sha256(x[0].tobytes()).hexdigest() for k, x in grid.items()}
    for k in grid:
        assert grid[k][0].shape[:1] == (984,)
        assert (
            len(
                set(p.tobytes() for p in new_poses(k))
                | set(p.tobytes() for p in stimuli.poses(k))
            )
            == 48
        )
    result = dict(
        seed=24831,
        excluded=sorted(excluded),
        eligible=len(pool),
        clips=clips,
        planning=tasks,
        grid=hashes,
        split=digest(ROOT / "episodes.json"),
        data=digest(ROOT / "data.json"),
        planner=digest(OUT / "planner_split.json"),
    )
    freeze(OUT / "partition.json", result)
    print(
        "pool",
        len(pool),
        "excluded",
        len(excluded),
        "clips",
        len(clips),
        "tasks",
        len(tasks),
        hashes,
        flush=True,
    )


def sources():
    from experiments.pusht.run import source

    paths = [
        "docs/mh_peira/PushT-replication-proposal.md",
        "experiments/pusht_extension/stimuli.py",
        "experiments/pusht_replication/design.py",
        "experiments/pusht_replication/train.py",
        "experiments/pusht_replication/develop.py",
        "tests/test_pusht_replication.py",
    ]
    return {**source(), **{k: digest(Path(k)) for k in paths}}


if __name__ == "__main__":
    prepare()
