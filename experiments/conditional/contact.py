"""Matched nonlinear predictor experiments. All physical probes are post hoc."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.linear_dynamics.env import DynamicsConfig, generate, observation_mixing
from experiments.linear_dynamics.runner import EnsembleWorldModel, _clip_independently
from mh_peira_svreg import MHPEIRALoss, SVRegLoss
from mh_peira_svreg.residual_peira import ResidualH1
from mh_peira_svreg.residual_projection import action_history
from mh_peira_svreg.spectral_probes import distance_correlation, heldout_r2, jaggedness

# k, target contact probability, object AR, distractor AR, initialization
CASES = {
    "scarce": (3, 0.05, 0.995, 0.2, "biased"),
    "joint": (4, 0.05, 0.995, 0.2, "biased"),
    "limited": (2, 0.05, 0.995, 0.2, "biased"),
    "easy": (6, 0.05, 0.995, 0.2, "standard"),
    "rare": (4, 0.01, 0.995, 0.2, "biased"),
    "frequent": (4, 0.20, 0.995, 0.2, "biased"),
    "short": (4, 0.05, 0.95, 0.2, "biased"),
    "background": (4, 0.05, 0.995, 0.99, "biased"),
    "object": (4, 0.05, 0.995, 0.2, "object"),
    "standard": (4, 0.05, 0.995, 0.2, "standard"),
    "medium": (4, 0.10, 0.995, 0.2, "biased"),
    "scalar": (1, 0.05, 0.995, 0.2, "biased"),
}
MAIN = ("SV", "H1", "CPA", "HistoryShuffle")
FULL = MAIN + ("Slow", "MH", "Time", "Both", "PairShuffle")
HISTORY = 10


def data(seed, case, split):
    _, rate, q, noise, _ = CASES[case]
    cfg = replace(
        DynamicsConfig(),
        object_phi=q,
        noise_phi=noise,
        noise_scale=1.5 * np.sqrt((1 - noise**2) / 0.96),
        burnin=256,
    )
    mixing = observation_mixing(seed)
    # Bisection on calibration trajectories with common innovations. No probe data.
    lo, hi = 0.001, 2.0
    radii = []
    for _ in range(9):
        r = (lo + hi) / 2
        obs = generate(seed + 300000, 24, 129, radius=r, config=cfg, mixing=mixing)
        f = float(obs["contacts"].mean())
        radii.append((abs(f - rate), r))
        if f < rate:
            lo = r
        else:
            hi = r
    radius = min(radii)[1]
    return {
        key: generate(
            seed + i * 1000000,
            32 if not i else 12,
            129,
            radius=radius,
            config=cfg,
            mixing=mixing,
        )
        for key, i in [
            ("train", 0),
            ("probe_fit", 2),
            (split, 1 if split == "validation" else 3),
        ]
    }


@torch.no_grad()
def measure(model, ds, split, device):
    def encode(part):
        return model.encode(
            torch.as_tensor(
                np.stack([d[part]["observations"] for d in ds]), device=device
            )
        )

    fit, z = encode("probe_fit"), encode(split)
    actions = torch.as_tensor(
        np.stack([d[split]["actions"] for d in ds]), device=device
    )
    # Roll forward under real commands without future observations.
    roll = z[:, :, :-5]
    predicted = {}
    for t in range(5):
        roll = model.predict(
            torch.cat((roll, roll[:, :, -1:]), 2), actions[:, :, t : t + roll.shape[2]]
        )
        if t in (0, 4):
            predicted[t + 1] = roll.cpu().numpy()
    rows = []
    for i, d in enumerate(ds):
        k = z.shape[-1]
        f, x = fit[i].cpu().numpy().reshape(-1, k), z[i].cpu().numpy().reshape(-1, k)
        y, v = d["probe_fit"]["states"].reshape(-1, 8), d[split]["states"].reshape(
            -1, 8
        )

        def probe(j):
            return heldout_r2(f, y[:, j : j + 2], x, v[:, j : j + 2])

        eig = np.linalg.eigvalsh(np.atleast_2d(np.cov(x.T))).clip(1e-14)
        p = eig / eig.sum()
        row = dict(
            arm=probe(0),
            obj=probe(2),
            joint=int(min(probe(0), probe(2)) >= 0.70),
            rank=np.exp(-p @ np.log(p)),
            geometry=distance_correlation(x, v[:, :2]),
            jagged=np.mean([jaggedness(a) for a in z[i].cpu().numpy()]),
            contact=d["train"]["contacts"].mean(),
            radius=d["train"]["radius"],
        )
        for h, zh in predicted.items():
            target = d[split]["states"][:, h : h + zh.shape[2], 2:4].reshape(-1, 2)
            row[f"pred{h}"] = heldout_r2(f, y[:, 2:4], zh[i].reshape(-1, k), target)
        rows.append(row)
    return rows


def train(ds, seeds, case, method, steps, alpha, split, device, write, fraction=1.0):
    k, _, _, _, init = CASES[case]
    reps = len(seeds)
    model = EnsembleWorldModel(
        ds,
        seeds,
        k,
        "biased" if init == "object" else init,
        gate=0.1 if method == "Slow" else None,
    ).to(device)
    if init == "object":
        with torch.no_grad():
            m = torch.tensor(
                np.stack([d["train"]["mixing"] for d in ds]), device=device
            )
            model.encoder.copy_(
                (model.encoder @ m)[:, :, [2, 3, 0, 1, 4, 5, 6, 7]] @ m.mT
            )
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    sv = SVRegLoss(64)
    residual = method in ("CPA", "Time", "Both", "HistoryShuffle")
    peira = (
        ResidualH1(k, replicas=reps, total_steps=steps, fraction=fraction)
        if residual
        else MHPEIRALoss(
            k,
            replicas=reps,
            total_steps=steps,
            horizons=(1, 2, 4, 8) if method == "MH" else (1,),
        )
    ).to(device)
    # Identical draws per seed, independent of method or seed batch composition.
    rng = [np.random.default_rng(s + 100000) for s in seeds]

    def draw(fn):
        return torch.as_tensor(np.stack([fn(g) for g in rng]), device=device)

    episodes = draw(lambda g: g.integers(32, size=(steps, 24, 1)))
    start = draw(lambda g: g.integers(129 - 16 - HISTORY, size=(steps, 24, 1)))
    dirs = draw(lambda g: g.standard_normal((steps, k, 64), dtype=np.float32))
    dirs = torch.nn.functional.normalize(dirs, dim=-2)
    index = torch.arange(reps, device=device)[:, None, None]
    obs, act = [
        torch.as_tensor(np.stack([d["train"][key] for d in ds]), device=device)
        for key in ("observations", "actions")
    ]
    tic = time.monotonic()
    diag = []
    for step in range(steps + 1):
        if step in {0, steps // 4, steps // 2, steps}:
            metrics = measure(model, ds, split, device)
            for j, (s, m) in enumerate(zip(seeds, metrics)):
                write(
                    dict(
                        case=case,
                        method=method,
                        seed=s,
                        step=step,
                        k=k,
                        split=split,
                        alpha=alpha,
                        projected=np.mean([a[j] for a in diag]) if diag else 0.0,
                        seconds=time.monotonic() - tic,
                        **m,
                    )
                )
        if step == steps:
            break
        e = episodes[:, step]
        times = start[:, step] + torch.arange(17 + HISTORY, device=device)
        z = model.encode(obs[index, e, times[..., HISTORY:]])
        actions = act[index, e, times[..., :-1]]
        loss = (
            (model.predict(z, actions[..., HISTORY:, :]) - z[:, :, 1:])
            .square()
            .mean((1, 2, 3))
        )
        loss = loss + sv(z, directions=dirs[:, step])
        if residual:
            hist = action_history(actions, HISTORY)
            if method == "HistoryShuffle":
                hist = hist.roll(1, dims=1)
            if method in ("Time", "Both"):
                # Time within episode, shared by sources at the same time.
                u = times[..., HISTORY:-1].float() / 128
                phase = torch.stack([torch.ones_like(u), u, u.square()], -1)
                hist = phase if method == "Time" else torch.cat([hist, phase], -1)
            out = peira(z, hist)
            if step % 50 == 0:
                diag.append(out["projected_fraction"].cpu().numpy())
            loss = loss + alpha * out["loss"]
        elif method == "Slow":
            b = z[..., -1:]
            loss = loss + b.diff(dim=2).square().mean((1, 2, 3)) / (
                2 * b.var((1, 2, 3), correction=0) + 1e-8
            )
        elif method != "SV":
            if method == "PairShuffle":
                z = torch.stack((z[:, :, :-1], z[:, :, 1:].roll(1, dims=1)), 3).flatten(
                    1, 2
                )
            loss = loss + alpha * peira(z)["loss"]
        if not torch.isfinite(loss).all():
            raise FloatingPointError((method, step))
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        _clip_independently(model)
        opt.step()
    print(
        case,
        method,
        alpha,
        "arm,obj,joint",
        np.round(
            [np.mean([m[key] for m in metrics]) for key in ("arm", "obj", "joint")], 4
        ),
        round(time.monotonic() - tic, 2),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["pilot", "confirm"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cases", nargs="+", choices=CASES)
    args = parser.parse_args()
    device = "cpu" if args.cpu else "cuda:0"
    if not args.cpu:
        from experiments.pusht_confirm.device import verify

        receipt = verify(0)
        receipt.pop("process_listing")
        print(json.dumps(receipt), flush=True)
    torch.use_deterministic_algorithms(True)
    pilot = args.phase == "pilot"
    cases = ("scarce", "joint") if pilot else (args.cases or CASES)
    seeds = list(range(5100, 5104) if pilot else range(5200, 5220))
    split = "validation" if pilot else "test"
    folder = args.path
    folder.mkdir(exist_ok=True, parents=True)
    for case in cases:
        part = folder / f"{case}.csv"
        if part.exists():
            continue
        ds = [data(s, case, split) for s in seeds]
        writer = None
        with part.with_suffix(".partial").open("w") as f:

            def write(row):
                nonlocal writer
                if writer is None:
                    writer = csv.DictWriter(f, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()

            methods = MAIN if pilot or case not in ("joint", "scarce") else FULL
            for method in methods:
                for alpha in (
                    [0.03, 0.1, 0.3] if pilot and method in ("H1", "CPA") else [0.1]
                ):
                    train(
                        ds,
                        seeds,
                        case,
                        method,
                        300 if pilot else 600,
                        alpha,
                        split,
                        device,
                        write,
                    )
        part.with_suffix(".partial").rename(part)
        print("sha256", case, hashlib.sha256(part.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
