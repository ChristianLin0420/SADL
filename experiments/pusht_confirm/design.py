"""Final PushT holdout and training-only matched motion sampling."""

import hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from experiments.pusht.design import digest, read, freeze, problems
from experiments.pusht.data import ROOT
from experiments.pusht_extension import stimuli
from experiments.pusht_replication.design import new_poses
from experiments.pusht_locality.diagnose import paths, OUT as OLD
from experiments.pusht_locality.design import sources as inherited
from mh_peira_svreg import MHPEIRALoss

OUT = ROOT.parent / "gate2af"
DEST = Path("docs/mh_peira/gate2a4")
SEEDS = tuple(range(4200, 4210))
ARMS = "AEML"
KEYS = [f"{s}_{a}" for s in SEEDS for a in ARMS]


def sources():
    files = [
        "docs/mh_peira/Gate-2A4.md",
        "tests/test_pusht_confirm.py",
        "experiments/pusht_locality/design.py",
    ]
    files += [
        f"experiments/pusht_confirm/{k}.py" for k in ["design", "develop", "train"]
    ]
    return {**inherited(), **{p: digest(p) for p in files}}


def grid():
    targets = {}
    for k in ["agent", "block"]:
        targets[k] = []
        for p in stimuli.poses(k):
            axis = np.flatnonzero(np.ptp(p, axis=0))[0] % 2
            col = 1 - axis + (2 if k == "block" else 0)
            p[:, col] += 13 if p[0, col] < 256 else -13
            p[:, axis + (2 if k == "agent" else 0)] -= 9
            targets[k].append(p)
        prior = (
            list(stimuli.poses(k))
            + list(new_poses(k))
            + list(paths(k, True))
            + list(paths(k, False))
        )
        assert len({p.tobytes() for p in prior + targets[k]}) == 120
    with patch.object(stimuli, "poses", lambda k: targets[k]):
        return stimuli.scenes()


def prepare():
    OUT.mkdir(exist_ok=True)
    past = read(OLD / "partition.json")
    manifest = read(ROOT / "episodes.json")
    ids = manifest["splits"]
    assert past["split"] == digest(ROOT / "episodes.json") and past["data"] == digest(
        ROOT / "data.json"
    )
    excluded = set(past["excluded"] + past["clips"] + [e for e, _ in past["planning"]])
    lengths = np.array(read(ROOT / "data.json")["lengths"])
    pool = sorted(e for e in ids["test"] if e not in excluded and lengths[e] >= 40)
    assert len(pool) == 198 and not set(pool) & set(ids["val"] + ids["train"])
    order = np.random.default_rng(24833).permutation(pool).tolist()
    clips, plan = order[:148], sorted(order[148:])
    tasks = problems(lengths, plan, 50)
    assert sorted(e for e, _ in tasks) == plan
    planner = dict(
        manifest,
        splits=dict(
            train=ids["train"],
            val=sorted(set(ids["val"] + ids["test"]) - set(plan)),
            test=plan,
        ),
    )
    for k in ["split_sha256", "ratios"]:
        planner.pop(k, None)
    freeze(OUT / "planner_split.json", planner)
    freeze(OUT / "data.json", dict(test=tasks))
    scenes = grid()
    freeze(OUT / "poses.json", {k: p.tolist() for k, (_, p) in scenes.items()})
    hashes = {
        k: hashlib.sha256(x.tobytes()).hexdigest() for k, (x, _) in scenes.items()
    }
    freeze(
        OUT / "partition.json",
        dict(
            seed=24833,
            eligible=len(pool),
            excluded=sorted(excluded),
            clips=clips,
            planning=tasks,
            grid=hashes,
            poses=digest(OUT / "poses.json"),
            planner=digest(OUT / "planner_split.json"),
            split=past["split"],
            data=past["data"],
        ),
    )
    assert digest(OLD / "ridges.json") == read(OLD / "freeze.json")["ridges"]
    freeze(OUT / "ridges.json", read(OLD / "ridges.json"))
    print(len(excluded), len(pool), len(clips), len(tasks), hashes)


def training_state(bank):
    state = np.full((bank.offset[-1], 5), np.nan)
    for ep in bank.ids["train"]:
        a, b = bank.offset[ep : ep + 2]
        state[a:b] = bank.file["state"][a:b, :5]
    return state


def magnitudes(x, h):
    u = x[:, h : h + 6] - x[:, :6]
    return np.stack(
        [
            np.linalg.norm(u[:, :, :2], axis=-1),
            np.linalg.norm(u[:, :, 2:4], axis=-1),
            np.abs(np.rad2deg(np.arctan2(np.sin(u[:, :, 4]), np.cos(u[:, :, 4])))),
        ],
        -1,
    ).reshape(-1, 3)


def select(x, seed, step):
    """Sort within strata using a private tie-breaker, then take common quotas."""
    rng = np.random.default_rng([74237, seed, step])
    mags = [magnitudes(x, h) for h in [1, 2]]
    z = np.vstack(mags)
    if not np.isfinite(z).all():
        raise ValueError("invalid state or split")
    cell = np.ravel_multi_index((z // 2).astype(int).T, (512, 512, 128))
    _, labels = np.unique(cell, return_inverse=True)
    codes = np.split(labels, 2)
    n = int(labels.max()) + 1
    counts = [np.bincount(c, minlength=n) for c in codes]
    quota = np.minimum(*counts)
    if quota.sum() == 0:
        raise ValueError("empty common support")
    chosen = []
    for c, count in zip(codes, counts):
        order = np.lexsort((rng.random(len(c)), c))
        rank = np.arange(len(c)) - np.repeat(count.cumsum() - count, count)
        chosen.append(order[rank < quota[c[order]]])
    assert np.array_equal(codes[0][chosen[0]], codes[1][chosen[1]])
    return chosen, mags


class Matched(MHPEIRALoss):
    def forward(self, z, **kw):
        flat = torch.as_tensor(self.chosen, device=z.device)
        b, t = flat // 6, flat % 6
        return super().forward(
            torch.stack([z[b, t], z[b, t + self.lag]], 1).float(), **kw
        )


if __name__ == "__main__":
    prepare()
