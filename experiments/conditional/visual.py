"""Frozen visual encoder diagnostic, using the original environment data splits."""

from pathlib import Path
import argparse
import hashlib
import json
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

import engine
from protocol import pilot_cell
from train_mixed import pilot_model, atomic_torch, atomic_json
from experiments.pusht.data import DATA, pixels
from experiments.cube.frames import Images, DEST
from experiments.pusht_confirm.device import verify
from experiments.cube.model import slowness
from mh_peira_svreg.residual_projection import action_history
from mh_peira_svreg.residual_peira import ResidualH1
from mh_peira_svreg import MHPEIRALoss, SVRegLoss

OUT = Path("runs/cpa/visual")
ARMS = ["SV", "H1", "CPA", "HistoryShuffle", "Slow", "PairShuffle", "Time", "Both"]


def read(path):
    return json.loads(Path(path).read_text())


def setup(task, seed):
    cube = task == "cube"
    base = Path("runs/cube") if cube else Path("runs/gate2a")
    info = read(base / "data.json")
    path = (
        base / f"{seed}_A/p100.pt"
        if cube
        else Path(f"runs/gate2af/{seed}_A/exports/pusht/weights_epoch_1.pt")
    )
    net, _ = pilot_model(pilot_cell(seed, 256), 25 if cube else 10)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.cuda().eval()
    net.encoder.requires_grad_(False)
    assert not net.predict_residual and net.frame_readout == "cls"
    return net, info, hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def sample(task, net, info):
    cube = task == "cube"
    rng = np.random.default_rng(981217)
    split = (
        read("runs/cube/split.json")
        if cube
        else read("runs/gate2a/episodes.json")["splits"]
    )
    with h5py.File(DEST if cube else DATA, "r") as ds:
        length, offset = (ds[k][:].astype(int).ravel() for k in ("ep_len", "ep_offset"))

        def take(name, n):
            ids = np.array(split[name])
            return rng.choice(ids[length[ids] >= 51], n, replace=False)

        if cube:
            fit, train = take("fit", 256), take("train", 1024)
        else:
            pool = take("train", 1280)
            train, fit = pool[:1024], pool[1024:]
        ids = np.r_[train, fit, take("val", 256)]
        assert len(set(ids)) == 1536
        start = rng.integers(10, length[ids] - (40 if cube else 39))
        i = (offset[ids] + start)[:, None] + np.arange(0, 40, 5)
        j = (offset[ids] + start)[:, None] + np.arange(-10, 40)
        assert (j[:, 0] >= offset[ids]).all() and (
            j[:, -1] < offset[ids] + length[ids]
        ).all()
        a = ds["action"][:][j]
        assert np.isfinite(a).all()
        a = torch.tensor(
            (a - info["mean"]) / info["std"], device="cuda", dtype=torch.float32
        )
        history = action_history(a, 10)[:, ::5][:, :7]
        # action_history has sources at primitive times 10..49 within each window
        phase = (start[:, None] + np.arange(0, 35, 5)) / length[ids, None]
        phase = torch.tensor(
            np.stack([np.ones_like(phase), phase, phase**2], -1),
            device="cuda",
            dtype=torch.float32,
        )
        actions = a[:, 10:].reshape(len(ids), 8, -1)
        if cube:
            states = np.concatenate(
                [
                    ds[k][:][i]
                    for k in ("privileged_block_0_pos", "proprio_effector_pos")
                ],
                -1,
            )
            fetch = Images()
        else:
            s = ds["state"][:][i]
            states = np.concatenate([s[:, :, 2:4], s[:, :, :2]], -1)

            def fetch(ix):
                return np.concatenate([ds["pixels"][u : u + 40 : 5] for u in ix[:, 0]])

        code = []
        for ix in np.split(i, 96):
            images = pixels(fetch(ix)).reshape(len(ix), 8, 3, 224, 224)
            code.append(net.encode({"pixels": images})["h_repr"].detach())
        return (
            torch.cat(code),
            actions,
            history,
            phase,
            states.astype(float),
            ids,
            start,
        )


def decode(x, y, u):
    center, sd = x.mean(0), x.std(0).clip(1e-8)
    x = (x - center) / sd
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean(0)))
    return (u - center) / sd @ w + y.mean(0)


@torch.no_grad()
def evaluate(net, h, a, states, gate):
    net.eval()
    z = net.projector(h.flatten(0, 1)).reshape_as(h)
    ctx = z[:, :3]
    for t in range(5):
        act = net.action_encoder(a[:, : 3 + t])[:, -3:]
        tmp = net.predict(ctx[:, -3:], act)[:, -1:]
        pred = tmp if gate is None else ctx[:, -1:] + gate * tmp
        ctx = torch.cat([ctx, pred], 1)
    scores = {}
    y = states[:256].reshape(-1, states.shape[-1])
    v = states[256:, -1]
    for stage, code in [("encoder", h), ("projected", z), ("rollout", ctx)]:
        fit = (
            (h if stage == "encoder" else z)[:256]
            .flatten(0, 1)
            .cpu()
            .numpy()
            .astype(float)
        )
        test = code[256:, -1].cpu().numpy().astype(float)
        res = decode(fit, y, test) - v
        each = 1 - (res**2).sum(0) / ((v - v.mean(0)) ** 2).sum(0)
        scores[stage] = dict(
            obj=float(each[2] if len(each) == 6 else each[:2].mean()),
            xy=float(each[:2].mean()),
            arm=float(each[len(each) // 2 :].mean()),
            rmse=float(
                np.sqrt(np.mean(res[:, 2] ** 2 if len(each) == 6 else res[:, :2] ** 2))
            ),
        )
    return scores


def run(task, seed, audit=False):
    torch.use_deterministic_algorithms(True)
    gpu = verify(0)
    gpu.pop("process_listing")
    d = OUT / f"{task}_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    net, info, sha = setup(task, seed)
    init = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    start = time.monotonic()
    h, a, w, phase, y, ids, pos = sample(task, net, info)
    print(task, seed, "encoded", h.shape, time.monotonic() - start, flush=True)
    np.savez(d / "episodes.npz", ids=ids, start=pos)
    seq = np.random.default_rng(seed + 100000).integers(1024, size=(64, 64))
    for arm in ARMS:
        dest = d / f"{arm}.json"
        if audit:
            if arm not in ("CPA", "H1", "SV", "HistoryShuffle"):
                continue
            receipt = d / f"{arm}.motion"
            if receipt.exists():
                continue
        elif dest.exists():
            continue
        net.load_state_dict(init)
        net.train()
        net.encoder.eval()
        gate = (
            torch.nn.Parameter(torch.full((192,), 0.1, device="cuda"))
            if arm == "Slow"
            else None
        )
        params = [p for p in net.parameters() if p.requires_grad] + (
            [] if gate is None else [gate]
        )
        opt = torch.optim.AdamW(params, lr=0.00005, weight_decay=0.001)
        sv = SVRegLoss(64)
        conditional = arm in ("CPA", "HistoryShuffle", "Time", "Both")
        aux = (
            ResidualH1(192, total_steps=len(seq))
            if conditional
            else MHPEIRALoss(192, horizons=(1,), total_steps=len(seq))
        ).cuda()
        torch.manual_seed(seed + 900000)
        logs = []
        for i, b in enumerate(seq):
            z = net.projector(h[b].flatten(0, 1)).reshape(64, 8, 192)
            pred = engine.pilot_predict(net, z, a[b])
            if gate is not None:
                pred = z[:, :-1] + gate * pred
            base, _, stats = engine.pilot_terms(z, pred, sv, None, seed * 100000 + i)
            loss = base
            if gate is not None:
                loss = loss + slowness(z)
            elif arm != "SV":
                if conditional:
                    features = {
                        "CPA": w[b],
                        "HistoryShuffle": w[b].roll(1, 0),
                        "Time": phase[b],
                        "Both": torch.cat([w[b], phase[b]], -1),
                    }[arm]
                    out = aux(z, features)
                    stats["projected_fraction"] = out["projected_fraction"]
                    stats["rank"] = out["rank"]
                else:
                    if arm == "PairShuffle":
                        z = torch.stack((z[:, :-1], z[:, 1:].roll(1, 0)), 2).flatten(
                            0, 1
                        )
                    out = aux(z)
                loss = loss + 0.003 * out["loss"]
                stats["energy"] = out["energy"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            logs.append({k: float(v) for k, v in stats.items()})
        scores = evaluate(net, h[1024:], a[1024:], y[1024:], gate)
        if audit:
            if __package__:
                from .routes import motion
            else:
                from routes import motion
            ref = read(dest)["scores"]
            diff = max(
                abs(score - ref[stage][k])
                for stage, g in scores.items()
                for k, score in g.items()
            )
            if diff > 0.0001:
                raise ValueError(("replication difference", diff))
            errors = motion(net, task, h[1024:1280], y[1024:1280])
            atomic_json(
                receipt,
                dict(arm=arm, seed=seed, task=task, max_score_diff=diff, errors=errors),
            )
            print(
                task,
                seed,
                arm,
                diff,
                {k: np.mean(v) for k, v in errors.items()},
                flush=True,
            )
            continue
        if task == "cube" and arm in ARMS[:6]:
            atomic_torch(
                d / f"{arm}.pt",
                dict(
                    model=net.state_dict(), gate=None if gate is None else gate.detach()
                ),
            )
        atomic_json(
            dest,
            dict(
                task=task,
                seed=seed,
                arm=arm,
                source=sha,
                gpu=gpu,
                logs=logs,
                scores=scores,
            ),
        )
        print(task, seed, arm, scores["projected"], scores["rollout"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["cube", "pusht"])
    ap.add_argument("seeds", nargs="+", type=int)
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()
    for seed in args.seeds:
        run(args.task, seed, args.audit)
