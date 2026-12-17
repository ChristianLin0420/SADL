"""Small validation-only downstream test. Use the inherited production CEM."""

import sys
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

if __package__:
    from .visual import ARMS, OUT, read, setup
else:
    from visual import ARMS, OUT, read, setup
from experiments.action_ranking.model import Frozen, encode, endpoint
from experiments.cube_lift import control
from experiments.pusht_confirm.device import verify
from train_mixed import atomic_json

ROOT = OUT.parent / "control"


def cases(data):
    previous = (
        read("runs/cube_lift/design.json")["cases"]
        + read("runs/action_ranking/design.json")["tasks"]
    )
    seen = {r["ep"] for r in previous}
    pool = read("runs/cube/split.json")["val"]
    seen.update(pool[:2])
    xyz = data["privileged_block_0_pos"][:].reshape(-1, 201, 3)
    dz = xyz[:, 25:, 2] - xyz[:, :-25, 2]
    rng = np.random.default_rng(229718)
    rows = []
    for ep in rng.permutation(pool):
        if ep in seen:
            continue
        sign = 1 if len(rows) % 2 == 0 else -1
        times = np.flatnonzero(sign * dz[ep] > 0.04)
        if len(times):
            rows.append(
                dict(
                    id=1100 + len(rows),
                    ep=int(ep),
                    start=int(rng.choice(times)),
                    direction="lift" if sign == 1 else "lower",
                    audit=False,
                    slot=len(rows) // 2,
                )
            )
        if len(rows) == 32:
            return rows
    raise RuntimeError("insufficient distinct validation goals")


class Model(Frozen):
    def __init__(self, seed, arm):
        self.key = f"{seed}_{arm}"
        self.net, stats, _ = setup("cube", seed)
        obj = torch.load(
            OUT / f"cube_{seed}/{arm}.pt", map_location="cuda", weights_only=True
        )
        self.net.load_state_dict(obj["model"])
        if obj["gate"] is not None:
            predict = self.net.predict
            self.net.predict = lambda z, a: z + obj["gate"] * predict(z, a)
        self.net.eval().requires_grad_(False)
        self.net.set_actor_warmstart(False)
        self.net.interpolate_pos_encoding = True
        self.mean, self.std = [
            torch.tensor(stats[k], dtype=torch.float32, device="cuda")
            for k in ("mean", "std")
        ]


@torch.inference_mode()
def bank(model):
    root = Path("runs/action_ranking")
    result = []
    for row in read(root / "design.json")["tasks"]:
        if row["split"] != "val":
            continue
        with np.load(root / f"bank_{row['id']:02d}.npz") as b:
            goal, start = encode(model.net, np.stack([b["goal"], b["start"]]))
            observed = encode(model.net, b["images"][:128])
            raw = torch.as_tensor(b["raw"][:128], device="cuda")
            predicted = endpoint(model.net, start[None], model.normalized(raw)[None])[0]
            dist = 100 * np.linalg.norm(b["pos"][:128, -1] - b["target"], axis=-1)
            item = dict(
                task=row["id"], direction=row["direction"], best_cm=float(dist.min())
            )
            for key, feat in [("observed", observed), ("predicted", predicted)]:
                costs = (feat - goal).square().sum(-1)
                assert torch.isfinite(costs).all()
                idx = int(costs.argmin())
                item[key] = float(dist[idx] - dist.min())
                item[key + "_choice"] = idx
            result.append(item)
    return result


def main(seed):
    ROOT.mkdir(parents=True, exist_ok=True)
    gpu = verify(0)
    gpu["egl_cuda_ordinal"] = control.verify_egl()
    torch.use_deterministic_algorithms(True)
    sim = control.env()
    router, library = control.Router(), control.Library()
    with h5py.File(control.DEST, "r") as data:
        rows = cases(data)
        initial = control.prepare_cases(
            sim, rows, data, router, "cpa", ROOT / f"route_{seed}.npz"
        )
    atomic_json(ROOT / f"cases_{seed}.json", rows)
    for arm in ARMS[:6]:
        m = Model(seed, arm)
        rank = ROOT / f"{m.key}.json"
        if not rank.exists():
            atomic_json(rank, bank(m))
        for mode in ("base", "matched"):
            trial = ROOT / f"cpa_{m.key}_{mode}/trial.npz"
            if not trial.exists():
                with patch.object(control, "ROOT", ROOT):
                    control.trial(
                        m,
                        sim,
                        rows,
                        initial,
                        router,
                        library,
                        mode,
                        "cpa",
                        gpu,
                        reuse=False,
                    )
            with np.load(trial) as out:
                assert not out["reused"].any() and out["egl"] == 0
                assert str(out["uuid"]) == gpu["cuda_uuid"]
                dist = np.linalg.norm(out["tr"] - out["goal"][:, None], axis=-1)
                hit = dist <= 0.04
                first = np.where(hit.any(1), 1 + hit.argmax(1), 0)
                assert np.array_equal(first, out["hit_time"])
                assert np.array_equal(
                    out["work"], 1280 * ((np.isfinite(dist).sum(1) + 4) // 5)
                )
    sim.close()


if __name__ == "__main__":
    main(int(sys.argv[1]))
