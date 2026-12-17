"""Shared task-supervised visual router and training-action library."""

import math
import time

import h5py
import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist

from experiments.action_ranking.bank import save_npz
from experiments.cube.frames import Images
from experiments.pusht.design import freeze, read, digest
from experiments.pusht_confirm.device import verify
from .design import DEST, ROOT, TOL


class Vision(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(48 * 5 * 5, 128), nn.SiLU(), nn.Linear(128, 6),
        )


def resize(images):
    x = torch.as_tensor(np.ascontiguousarray(images), device="cuda").permute(0, 3, 1, 2)
    return nn.functional.interpolate(x.float().div_(255), (80, 80), mode="bilinear",
                                     align_corners=False, antialias=True)


class Router:
    def __init__(self):
        receipt = read(ROOT / "router.json")
        path = ROOT / "vision.pt"
        assert digest(path) == receipt["weights"]
        obj = torch.load(path, map_location="cuda", weights_only=True)
        self.net = Vision().cuda().eval()
        self.net.load_state_dict(obj["net"])
        self.center, self.scale = obj["center"], obj["scale"]
        self.guard = receipt["guard_m"]

    @torch.inference_mode()
    def pixels(self, images):
        return (self.net(resize(images)) * self.scale + self.center).cpu().numpy()

    def route(self, current, goal):
        dz = goal[..., 2] - current[..., 2]
        return dz, dz - self.guard > TOL

    def fetch(self, store, indices):
        return np.concatenate([self.pixels(store(group)) for group in batches(indices, 128)])


def batches(indices, batch):
    for i in range(0, len(indices), batch):
        yield indices[i:i + batch]


def prepare_router():
    start = time.monotonic()
    receipt = verify(0)
    torch.manual_seed(60718)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(60718)
    design = read(ROOT / "design.json")
    fit = (np.asarray(design["fit"])[:, None] * 201 + np.linspace(0, 200, 32).round()).astype(int).ravel()
    cal = (np.asarray(design["calibration"])[:, None] * 201 + np.linspace(0, 175, 24).round()).astype(int).ravel()
    img = Images()
    with h5py.File(DEST, "r") as ds:
        y = np.concatenate([ds[k][:] for k in ("privileged_block_0_pos", "proprio_effector_pos")], axis=1)
    x = torch.cat([resize(img(ids)) for ids in batches(fit, 128)])
    targets = torch.as_tensor(y[fit], device="cuda", dtype=torch.float32)
    center, scale = targets.mean(0), targets.std(0).clamp_min(1e-4)
    target = (targets - center) / scale
    net = Vision().cuda()
    optim = torch.optim.AdamW(net.parameters(), lr=0.001)
    for epoch in range(24):
        for group in batches(rng.permutation(len(fit)), 128):
            i = torch.as_tensor(group, device="cuda")
            loss = (net(x[i]) - target[i]).square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        if (epoch + 1) % 4 == 0:
            print("Vision epoch", epoch + 1, "last batch", float(loss.detach()), flush=True)
    net.eval()
    with torch.inference_mode():
        def xyz(ids):
            return np.concatenate([(net(resize(img(i))) * scale + center).cpu().numpy() for i in batches(ids, 128)])
        a, b = xyz(cal), xyz(cal + 25)
    true_delta = y[cal + 25, 2] - y[cal, 2]
    predicted = b[:, 2] - a[:, 2]
    n = len(cal)
    guard = max(0., float(np.sort(predicted - true_delta)[min(n - 1, math.ceil(.99 * (n + 1)) - 1)]))
    weights = ROOT / "vision.pt"
    torch.save(dict(net=net.state_dict(), center=center, scale=scale), weights)
    save_npz(ROOT / "calibration.npz", index=cal, pred=predicted, true=true_delta)
    freeze(ROOT / "router.json", dict(guard_m=guard, weights=digest(weights), gpu=receipt["cuda_uuid"],
                                     fit_frames=len(fit), calibration_pairs=n,
                                     xyz_mae_m=np.abs(a - y[cal]).mean(0).tolist(),
                                     seconds=time.monotonic() - start))
    print("Router calibration margin", guard, flush=True)


def features(start, goal):
    return np.concatenate([start[..., 3:] - start[..., :3], start[..., 2:3], goal[..., :3] - start[..., :3]], axis=-1)


def prepare_library():
    verify(0)
    start = time.monotonic()
    router = Router()
    from experiments.action_ranking.bank import CUBE
    train = np.asarray(read(CUBE / "split.json")["train"])
    with h5py.File(DEST, "r") as ds:
        height = ds["privileged_block_0_pos"][:].reshape(-1, 201, 3)[..., 2]
        action = ds["action"][:]
    rng = np.random.default_rng(7298)
    catalog = []
    for ep in sorted(train):
        z = height[ep]
        windows = np.lib.stride_tricks.sliding_window_view(z, 26)
        # The support library uses training-only physical outcomes. Keep a mix
        # of low and elevated starts and windows with a stable late endpoint.
        rise = windows[:, -1] - windows[:, 0]
        stable = np.ptp(windows[:, -5:], axis=1) <= .025
        pool = (
            np.flatnonzero((rise > .04) & (windows[:, 0] <= z.min() + .03)),
            np.flatnonzero((rise > .04) & (windows[:, 0] > z.min() + .03)),
            np.flatnonzero((rise > .02) & stable),
        )
        picked = []
        for candidates in pool:
            for index in rng.permutation(candidates):
                if all(abs(index - j) >= 5 for j in picked):
                    picked.append(int(index))
                    break
        if not picked:
            continue
        catalog.extend(ep * 201 + index for index in picked)
    indices = np.asarray(sorted(catalog))
    store = Images()
    x = features(router.fetch(store, indices), router.fetch(store, indices + 25))
    raw = action[indices[:, None] + np.arange(25)]
    assert raw.shape == (len(indices), 25, 5) and np.isfinite(raw).all()
    sigma = np.std(x, axis=0).clip(.005)
    save_npz(ROOT / "library.npz", indices=indices, z=x, sigma=sigma, raw=raw)
    freeze(ROOT / "library.json", dict(windows=len(indices), episodes=len(np.unique(indices // 201)),
                                      sha=digest(ROOT / "library.npz"),
                                      router_sha=digest(ROOT / "router.json"),
                                      seconds=time.monotonic() - start))
    print("Training windows", len(indices), flush=True)


class Library:
    def __init__(self):
        with np.load(ROOT / "library.npz") as source:
            self.indices, self.sigma, self.raw = (source[k] for k in ("indices", "sigma", "raw"))
            self.x = source["z"] / self.sigma

    def sample(self, query, generator, mode):
        if mode == "matched":
            distance = cdist((query / self.sigma)[None], self.x, "sqeuclidean")[0]
            order = np.argsort(distance, kind="stable")
        elif mode == "random":
            order = generator.permutation(len(self.indices))
        else:
            raise ValueError(mode)
        ep = self.indices[order] // 201
        _, first = np.unique(ep, return_index=True)
        selected = order[np.sort(first)[:20]]
        return self.raw[selected], self.indices[selected]


if __name__ == "__main__":
    import sys
    {"fit": prepare_router, "library": prepare_library}[sys.argv[1]]()
