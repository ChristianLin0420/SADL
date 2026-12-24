"""Maximum-cardinality equal-time cross-episode matching with common support."""

import hashlib
from pathlib import Path
import numpy as np

ROOT = Path("runs/correspondence")
OLD = Path("runs/cube")
K = 2531
STEPS = 2 * K
SEEDS = tuple(range(4300, 4312))


def arrange(frames, priorities):
    """Each cluster is one source time. Episode blocks are contiguous."""
    ep, t = np.divmod(frames, 201)
    # Stable tie break for repeated episodes. A bijective permutation of episode IDs.
    order = np.argsort(t * 10000 + priorities[ep], kind="stable")
    label = frames[order]
    start = np.flatnonzero(np.r_[True, label[1:] != label[:-1]])
    size = np.diff(np.r_[start, len(order)])
    count = np.bincount(t, minlength=201)
    # If one episode owns more than half, discard only its unmatchable excess.
    excess = 2 * size - count[t[order[start]]]
    bad = excess > 0
    if bad.any():
        change = np.zeros(len(order) + 1, np.int32)
        np.add.at(change, start[bad], 1)
        np.add.at(change, start[bad] + excess[bad], -1)
        order = order[change.cumsum()[:-1] == 0]
    group = t[order]
    n = np.bincount(group, minlength=201)
    first = n.cumsum() - n
    pos = np.arange(len(order)) - first[group]
    partner = order[first[group] + (pos + n[group] // 2) % n[group]]
    assert np.all(ep[order] != ep[partner]) and np.array_equal(group, t[partner])
    assert np.array_equal(np.sort(order), np.sort(partner))
    # Preserve source slot order and use a canonical matched grid in both treatments.
    idx = np.argsort(order)
    return order[idx], partner[idx]


def frames_for(batch):
    return (batch[:, None] + np.arange(0, 35, 5)).ravel()


def assignments(order, seed):
    rng = np.random.default_rng(seed + 417000)
    for batch in order[K:]:
        src = frames_for(batch)
        i, j = arrange(src, rng.permutation(10000))
        yield src, i, j


def fingerprint(h, i, j):
    h.update(np.asarray([len(i)], dtype="<i4").tobytes())
    h.update(np.stack([i, j]).astype("<i2").tobytes())


def audit():
    import hdf5plugin, h5py
    from experiments.pusht.design import read, digest, freeze

    cfg = read(OLD / "freeze.json")
    for f, sha in cfg["files"].items():
        assert digest(f) == sha, f
    starts = np.load(OLD / "starts.npy")
    train = np.isin(np.arange(10000), read(OLD / "split.json")["train"])
    assert train[starts // 201].all()
    with h5py.File(OLD / "cube_single_expert.h5", "r") as ds:
        states = np.c_[
            ds["privileged_block_0_pos"][:], ds["proprio_effector_pos"][:]
        ].astype(float)
        contact = ds["proprio_gripper_contact"][:].ravel() > 0
    selected = {}
    manifest = read("docs/mh_peira/cube/pairing.json")
    overall = np.zeros((201, 2), dtype=np.int64)
    for seed in SEEDS:
        key = f"{seed}_A"
        path = OLD / key
        order = (
            np.random.default_rng(seed)
            .permutation(starts)[: STEPS * 256]
            .reshape(STEPS, 256)
        )
        assert (
            hashlib.sha256(order.tobytes()).hexdigest()
            == manifest[key]["initial"]["order"]
        )
        parent = digest(path / "parent.pt")
        assert parent == manifest[f"{seed}_L"]["fork"]["parent"]
        h = hashlib.sha256()
        count = np.zeros_like(overall)
        moments = np.zeros((2, 6, 2))
        lo = 1792
        for src, i, j in assignments(order, seed):
            fingerprint(h, i, j)
            lo = min(lo, len(i))
            count[:, 0] += np.bincount(src % 201, minlength=201)
            count[:, 1] += np.bincount(src[i] % 201, minlength=201)
            x = src[i]
            for a, u in enumerate([i, j]):
                y = src[u] + 5
                delta = states[y] - states[x]
                values = np.array(
                    [
                        np.linalg.norm(delta[:, :3], axis=1) * 100,
                        np.linalg.norm(delta[:, 3:], axis=1) * 100,
                        np.abs(delta[:, 2]) * 100,
                        contact[x],
                        contact[y],
                        contact[x] != contact[y],
                    ],
                    float,
                )
                moments[a, :, 0] += values.sum(1)
                moments[a, :, 1] += (values**2).sum(1)
        total, used = map(int, count.sum(0))
        assert total == K * 1792 and used / total >= 0.95 and lo > 0
        overall += count
        selected[str(seed)] = dict(
            parent=parent,
            order=manifest[key]["initial"]["order"],
            sha=h.hexdigest(),
            total=total,
            used=used,
            minimum=lo,
            moments=moments.tolist(),
            by_time=count.tolist(),
        )
        print(seed, used, total, used / total, lo, flush=True)
    assert (overall[:, 1][overall[:, 0] > 0] > 0).all()
    freeze(
        ROOT / "support.json",
        dict(
            seeds=selected,
            by_time=overall.tolist(),
            features=[
                "cube_cm",
                "arm_cm",
                "vertical_cm",
                "contact_start",
                "contact_end",
                "contact_switch",
            ],
            old=digest(OLD / "freeze.json"),
        ),
    )


if __name__ == "__main__":
    audit()
