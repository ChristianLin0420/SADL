"""Use one immutable episode partition for training, readouts and planning."""

from pathlib import Path
from types import SimpleNamespace

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from .design import SHA, digest, freeze, problems, read, windows

ROOT = Path("runs/gate2a").resolve()
DATA = Path("/root/shared_wm_data/hf/datasets/pusht_expert_train.h5")


def prepare():
    import engine  # noqa: F401 - expose release modules
    from utils import (
        make_episode_split_manifest,
        load_episode_split_manifest,
        RawZeroActionProcessor,
    )
    from stable_worldmodel.envs.pusht import PushT

    ROOT.mkdir(parents=True, exist_ok=True)
    if digest(DATA) != SHA:
        raise ValueError("unexpected PushT bytes")
    with h5py.File(DATA) as f:
        import hashlib

        lengths, offsets = f["ep_len"][:].astype(int), f["ep_offset"][:].astype(int)
        states = f["state"][:]
        if len(
            {
                hashlib.sha256(states[i : i + n].tobytes()).digest()
                for i, n in zip(offsets, lengths)
            }
        ) != len(lengths):
            raise ValueError("duplicate state trajectories")
        ds = SimpleNamespace(lengths=lengths)
        if not np.array_equal(offsets, np.r_[0, np.cumsum(lengths)[:-1]]) or sum(
            lengths
        ) != len(f["pixels"]):
            raise ValueError("episode boundaries")
        split = make_episode_split_manifest(
            ds, dataset_name="pusht_expert_train", seed=901
        )
        freeze(ROOT / "episodes.json", split)
        ids = load_episode_split_manifest(ROOT / "episodes.json", ds)["split_arrays"]
        tasks = problems(lengths, ids["test"], 50)
        smoke = problems(lengths, ids["train"], 1)
        col = "episode_idx" if "episode_idx" in f else "ep_idx"
        if not np.array_equal(
            f[col][:].flatten(), np.repeat(np.arange(len(lengths)), lengths)
        ):
            raise ValueError("stored episode ID mismatch")
        if not np.array_equal(
            f["step_idx"][:].flatten(),
            np.arange(sum(lengths)) - np.repeat(offsets, lengths),
        ):
            raise ValueError("stored step ID mismatch")
        actions = f["action"][:]
        stats = RawZeroActionProcessor.fit(
            actions[np.repeat(np.isin(np.arange(len(lengths)), ids["train"]), lengths)]
        )
        starts = windows(lengths, ids["train"])
        if not all(np.isfinite(actions[starts + i]).all() for i in range(35)):
            raise ValueError("missing action in predictor context")
        p = PushT()
        replay = []
        for e in ids["train"][:8]:
            p.reset(seed=int(e))
            i = offsets[e]
            state = f["state"][i]
            p._set_state(state)
            current = p._get_obs()
            future = p.step(actions[i])[0]["state"]
            error = np.linalg.norm(future[:4] - f["state"][i + 1, :4])
            replay.append(
                dict(
                    episode=int(e),
                    xy_reset=float(np.linalg.norm(current[:4] - state[:4])),
                    angle_reset=float(
                        abs(np.angle(np.exp(1j * (current[4] - state[4]))))
                    ),
                    next_xy=float(error),
                )
            )
        p.close()
        record = dict(
            sha256=SHA,
            lengths=lengths.tolist(),
            fields={k: list(f[k].shape) for k in f},
            replay=replay,
            test=tasks,
            train=smoke,
            count=len(starts),
            mean=stats.mean_.tolist(),
            std=stats.scale_.tolist(),
            episodes=digest(ROOT / "episodes.json"),
            modified=DATA.stat().st_mtime_ns,
        )
        print(
            {k: v for k, v in record.items() if k not in ("test", "lengths")},
            flush=True,
        )
        if np.median([r["next_xy"] for r in replay]) > 5:
            raise ValueError("check action alignment")
        freeze(ROOT / "data.json", record)


def pixels(x):
    t = torch.as_tensor(x, device="cuda").permute(0, 3, 1, 2).float() / 255.0
    t = (t - t.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / t.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    if t.shape[-2:] == (224, 224):
        return t
    return F.interpolate(
        t, (224, 224), mode="bilinear", align_corners=False, antialias=True
    )


def training_cache():
    """Disk-backed raw uint8 cache, populated only for train episodes."""
    import shutil

    info = read(ROOT / "data.json")
    name = ROOT / ("train-" + digest(ROOT / "episodes.json") + ".npy")
    if name.exists():
        return np.load(name, mmap_mode="r")
    eps = read(ROOT / "episodes.json")["splits"]["train"]
    lengths = np.array(info["lengths"])
    offsets = np.r_[0, lengths.cumsum()]
    shape = tuple(info["fields"]["pixels"])
    if (
        shutil.disk_usage(ROOT).free
        < lengths[eps].sum() * np.prod(shape[1:]) + 20 * 2**30
    ):
        raise RuntimeError("insufficient cache space")
    tmp = name.with_suffix(".partial")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype="uint8", shape=shape)
    with h5py.File(DATA, rdcc_nbytes=128 << 20) as f:
        src = f["pixels"]
        for n, e in enumerate(eps):
            sl = slice(offsets[e], offsets[e + 1])
            out[sl] = src[sl]
            if n % 1000 == 0:
                print("cache", n, len(eps), flush=True)
    out.flush()
    tmp.replace(name)
    return np.load(name, mmap_mode="r")


class Bank:
    def __init__(self, final=False, dev=False):
        self.info = info = read(ROOT / "data.json")
        if (
            info["sha256"] != SHA
            or info["modified"] != DATA.stat().st_mtime_ns
            or digest(ROOT / "episodes.json") != info["episodes"]
        ):
            raise ValueError("changed data or split")
        self.ids = read(ROOT / "episodes.json")["splits"]
        self.lengths = np.array(info["lengths"])
        self.offset = np.r_[0, self.lengths.cumsum()]
        self.starts = windows(self.lengths, self.ids["train"])
        assert len(self.starts) == info["count"]
        self.file = f = h5py.File(DATA)
        self.actions = torch.as_tensor(
            ((np.nan_to_num(f["action"][:]) - info["mean"]) / info["std"]).astype("f"),
            device="cuda",
        )
        if not final:
            # Random windows reuse each image up to eight times. Avoid small HDF5 reads.
            self.rgb = training_cache()
            if (
                list(self.rgb.shape) != info["fields"]["pixels"]
                or self.rgb.dtype != np.uint8
            ):
                raise ValueError("cache schema mismatch")
            for i in self.starts[::10000]:
                if not np.array_equal(self.rgb[i], f["pixels"][i]):
                    raise ValueError("cache differs from source")
        self.probes = {}
        for name in (
            [] if dev else (["train", "val", "test"] if final else ["train", "val"])
        ):
            # Fixed, evenly spaced non-crossing clips, one per episode up to the cap.
            eps = np.random.default_rng(901).permutation(self.ids[name])
            eps = [e for e in eps if self.lengths[e] >= 40][
                : 1024 if name == "train" else 512
            ]
            i = np.array([self.offset[e] + (self.lengths[e] - 40) // 2 for e in eps])
            rows = i[:, None] + np.arange(0, 40, 5)

            def fetch(key):
                src = (
                    self.rgb
                    if not final and name == "train" and key == "pixels"
                    else f[key]
                )
                return np.concatenate([src[r[0] : r[-1] + 1 : 5] for r in rows])

            s = fetch("state").astype(float)
            y = np.column_stack((s[:, :4], np.sin(s[:, 4]), np.cos(s[:, 4])))
            self.probes[name] = (np.array(eps), fetch("pixels"), y)

    def images(self, starts):
        return self.rgb[(starts[:, None] + np.arange(0, 40, 5)).flatten()]

    def batch(self, starts, images=None):
        x = pixels(self.images(starts) if images is None else images)
        a = self.actions[
            torch.as_tensor(starts[:, None] + np.arange(40), device="cuda")
        ]
        return x.reshape(len(starts), 8, 3, 224, 224), a.reshape(len(starts), 8, -1)


if __name__ == "__main__":
    prepare()
