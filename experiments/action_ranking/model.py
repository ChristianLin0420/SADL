"""Frozen model, verified batched predictor and supervised XYZ readout."""

from pathlib import Path

import hydra
import numpy as np
import torch
from experiments.cube.frames import Images
from experiments.cube.train import pixels, load
from experiments.pusht.design import read, digest
from .bank import ROOT, CUBE, POOL, save_npz


@torch.inference_mode()
def encode(net, images):
    return torch.cat(
        [
            net.encode({"pixels": pixels(batch)[:, None]})["emb"][:, 0]
            for batch in np.array_split(images, (len(images) + 127) // 128)
        ]
    )


def endpoint(net, z, actions):
    # Exact equivalent of JEPA.rollout for one observed frame.
    batch, samples, horizon, _ = actions.shape
    z = z[:, None].expand(batch, samples, -1).flatten(0, 1)[:, None]
    actions = actions.flatten(0, 1)
    for step in range(horizon):
        context = net.predictor.pos_embedding.size(1)
        # Embed all actions up to the current step, as in get_cost.
        act = net.action_encoder(actions[:, : step + 1])[:, -context:]
        pred = net.predict(z[:, -context:], act)[:, -1:]
        z = torch.cat([z, pred], 1)
    return z[:, -1].reshape(batch, samples, -1)


class Frozen:
    def __init__(self, key, ref):
        path = Path(ref["path"])
        assert digest(path / "p100.pt") == ref["weight"]
        assert digest(path / "contract.json") == ref["contract"]
        self.net = hydra.utils.instantiate(read(path / "contract.json")["config"])
        self.net.load_state_dict(load(path / "p100.pt"))
        self.net.cuda().eval().requires_grad_(False)
        self.net.set_actor_warmstart(False)
        self.net.interpolate_pos_encoding = True
        self.key = key
        d = read(CUBE / "data.json")
        self.mean = torch.tensor(d["mean"], dtype=torch.float32, device="cuda")
        self.std = torch.tensor(d["std"], dtype=torch.float32, device="cuda")

    @torch.inference_mode()
    def fit(self, cache):
        file = ROOT / (self.key + "_decoder.npz")
        if not file.exists():
            with np.load(CUBE / "fit.npz") as f:
                ix = np.random.default_rng(7811).choice(
                    len(f["idx"]), 8000, replace=False
                )
                ids = f["idx"][ix]
                xyz = f["y"][ix, :3].astype(float)
            features = []
            for group in np.array_split(ids, 64):
                features.append(encode(self.net, cache(group)).cpu().numpy())
            z = np.concatenate(features).astype(float)
            mu = z.mean(0)
            sd = z.std(0).clip(1e-8)
            x = (z - mu) / sd
            b = xyz.mean(0)
            w = (
                np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (xyz - b))
                / sd[:, None]
            )
            save_npz(file, weight=w, bias=b - mu @ w, idx=ids)
        with np.load(file) as d:
            self.w = torch.from_numpy(d["weight"]).float().cuda()
            self.b = torch.from_numpy(d["bias"]).float().cuda()

    def normalized(self, raw):
        return ((raw - self.mean) / self.std).reshape(*raw.shape[:-2], 5, 25)

    def scores(self, z, goal):
        diff = z - goal[:, None]
        return diff.square().sum(-1), (diff @ self.w).square().sum(-1)

    @torch.inference_mode()
    def bank(self, b, verify=False):
        net = self.net
        im = encode(net, b["start"][None])
        goal = encode(net, b["goal"][None])
        future = encode(net, b["images"])[None]
        raw = torch.as_tensor(b["raw"], device="cuda")
        actions = self.normalized(raw)[None]
        z = endpoint(net, im, actions)
        pred, predict_xyz = self.scores(z, goal)
        actual, actual_xyz = self.scores(future, goal)
        if verify:
            x = pixels(b["start"][None])[:, None, None].expand(
                -1, actions.size(1), -1, -1, -1, -1
            )
            y = pixels(b["goal"][None])[:, None, None].expand_as(x)
            fixed = net.get_cost({"pixels": x, "goal": y}, actions)
            torch.testing.assert_close(pred, fixed, atol=0.002, rtol=2e-5)
        dec_goal = (goal @ self.w + self.b).flatten()
        lab = torch.as_tensor(b["pos"][:, -1], device="cuda", dtype=torch.float32)
        return (
            torch.stack(
                [
                    pred[0],
                    actual[0],
                    predict_xyz[0],
                    actual_xyz[0],
                    (z - future).square().sum(-1)[0],
                    ((z @ self.w + self.b) - lab).square().sum(-1)[0],
                    ((future @ self.w + self.b) - lab).square().sum(-1)[0],
                    (lab - dec_goal).square().sum(-1),
                ]
            )
            .cpu()
            .numpy()
        )


def open_loop(split):
    from experiments.pusht_confirm.device import verify

    gpu = verify(0)
    print("Physical device", gpu["physical_gpu"], gpu["cuda_uuid"], flush=True)
    torch.use_deterministic_algorithms(True)
    design = read(ROOT / "design.json")
    rows = [r for r in design["tasks"] if r["split"] == split]
    cache = Images()
    paths = [ROOT / f"bank_{r['id']:02d}.npz" for r in rows]
    banks = []
    for p in paths:
        with np.load(p) as b:
            banks.append(dict(b))
    for key, ref in design["checkpoints"].items():
        dst = ROOT / f"{key}_{split}.npz"
        if dst.exists():
            continue
        model = Frozen(key, ref)
        model.fit(cache)
        scores = np.stack([model.bank(b, verify=i == 0) for i, b in enumerate(banks)])
        assert scores.shape == (len(rows), 8, 136) and np.isfinite(scores).all()
        save_npz(dst, scores=scores, task=[r["id"] for r in rows], sha=ref["weight"])
        print(key, split, flush=True)
        del model


if __name__ == "__main__":
    import sys

    open_loop(sys.argv[1])
