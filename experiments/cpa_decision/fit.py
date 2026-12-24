"""Candidate-specific joint visual outcomes. Tests never enter normalization or training."""

from .tasks import D, R, N, C, T
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from experiments.cpa_pusht.data import model, receipt, SEEDS, dump, sha
from experiments.cpa_pusht.score import native
from scipy.stats import binomtest

METHODS = ["A", "E", "H1", "spectral", "CPA"]
MARGINS = [0.0, 0.05, 0.15, 0.30]


def protect(q, ref, target):
    # Only training-pool calibration episodes. One draw per episode.
    ix = np.arange(C)
    best = q.argmax(1)
    gain = q[ix, best] - q[ix, ref]
    candidates = []
    for margin in MARGINS:
        change = gain > margin
        delta = target[ix, np.where(change, best, ref)].astype(int) - target[
            ix, ref
        ].astype(int)
        w, l = int((delta > 0).sum()), int((delta < 0).sum())
        p = binomtest(w, w + l, 0.5, alternative="greater").pvalue if w + l else 1.0
        candidates.append(
            dict(margin=margin, wins=w, losses=l, p=float(p), changes=int(change.sum()))
        )
    passed = [v for v in candidates if v["p"] <= 0.05 / (50 * 4)]
    return dict(
        tests=candidates,
        threshold=(
            max(passed, key=lambda x: x["wins"] - x["losses"])["margin"]
            if passed
            else 2.0
        ),
    )


def features(a, context, z):
    # Cumulative displacements augment raw commands. Inputs have no candidate index.
    n, k = a.shape[:2]
    parts = [a.reshape(n, k, -1), a.cumsum(2)[:, :, 4::5].reshape(n, k, -1)]
    x = context.reshape(n, -1)
    if z is not None:
        x = np.concatenate([x, z[:, 2], z[:, 3] - z[:, 2], z[:, 2] - z[:, 1]], axis=1)
    return np.concatenate([*parts, np.broadcast_to(x[:, None], (n, k, len(x[0])))], -1)


def train_head(seed, fit, test, z):
    torch.manual_seed(seed)
    shape = fit["actions"].shape[:2]
    parts = []
    for b, rows in [(fit, slice(None, N + C)), (test, slice(N + C, None))]:
        a = features(b["actions"], b["context"], None if z is None else z[rows])
        parts.append(a.reshape(-1, a.shape[-1]))
    n = N * shape[1]
    x = torch.as_tensor(np.concatenate(parts), device="cuda", dtype=torch.float32)
    mu = x[:n].mean(0)
    sd = x[:n].std(0).clamp(min=1e-5)
    x = ((x - mu) / sd).clamp(-6, 6)
    y = torch.tensor(
        fit["labels"][:N].reshape(n, 4), device="cuda", dtype=torch.float32
    )
    # Only fit rows update network. First three logits predict event probabilities per mode.
    net = nn.Sequential(
        nn.Linear(x.size(1), 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, 7),
    ).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    history = []
    gen = torch.Generator(device="cuda").manual_seed(seed + 115)
    for epoch in range(16):
        losses = []
        for j in torch.randperm(n, device="cuda", generator=gen).split(512):
            o = net(x[j])
            gate = y[j, 3:]
            pred = o[:, :3] * (1 - gate) + o[:, 3:6] * gate
            loss = bce(pred, y[j, :3]) + bce(o[:, 6:], gate)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        history.append(torch.stack(losses).mean().item())
    with torch.no_grad():
        p = net(x[n:]).sigmoid()
        mass = y[:, 3].mean()
        sw = (1 - p[:, 6:]) * p[:, :3] + p[:, 6:] * p[:, 3:6]
        ct = (1 - mass) * p[:, :3] + mass * p[:, 3:6]
        out = torch.cat([sw, ct, p], 1).cpu().numpy()
    assert np.isfinite(out).all()
    return (
        out[: C * 32].reshape(C, 32, -1),
        out[C * 32 :].reshape(T, 64, -1),
        history,
        dict(model=net.state_dict(), mu=mu, sd=sd, mass=mass),
    )


def rgb(b):
    x = np.stack([b["source"], b["source"], b["source"], b["target"]], axis=1)
    return np.concatenate([x[:, :, :4], np.cos(x[:, :, 4:]), np.sin(x[:, :, 4:])], 2)


def evaluate(net, z, b, rows, meta):
    actions = (b["actions"][rows] - meta["mean"]) / meta["std"]
    context = (b["context"][rows] - meta["mean"]) / meta["std"]
    return np.concatenate(
        [
            native(
                net,
                z[i : i + 16],
                context[i : i + 16].reshape(-1, 2, 5, 2),
                actions[i : i + 16].reshape(
                    len(z[i : i + 16]), actions.shape[1], 5, 5, 2
                ),
            )
            for i in range(0, len(z), 16)
        ]
    )


def main():
    dump(D / "fit_device.json", receipt())
    meta = json.loads((D / "tasks.json").read_text())
    fit, test = [dict(np.load(D / (k + ".npz"))) for k in ["fit", "test"]]
    for s in SEEDS:
        for key in METHODS + ["actions", "rgb"]:
            tag = f"{s}_{key}"
            path = D / (tag + ".npz")
            if path.exists():
                continue
            t = time.time()
            z = None
            data = {}
            if key in METHODS:
                cache = R / (tag + ".npy")
                while not cache.exists():
                    time.sleep(1)
                z = np.load(cache)
                net = model(s, key)
                data["calnative"] = evaluate(
                    net, z[N : N + C], fit, slice(N, None), meta
                )
                data["native"] = evaluate(net, z[N + C :], test, slice(None), meta)
                del net
            elif key == "rgb":
                z = np.concatenate([rgb(fit), rgb(test)])
            cal, score, loss, w = train_head(s, fit, test, z)
            audit = {}
            if key in METHODS:
                audit = protect(
                    cal[:, :, 0], data["calnative"].argmin(1), fit["labels"][N:, :, 0]
                )
                audit["features"] = sha(cache)
            wt = R / (tag + ".pt")
            torch.save(w, wt)
            dump(
                D / (tag + ".json"),
                dict(**audit, loss=loss, sha=sha(wt), seconds=time.time() - t),
            )
            np.savez_compressed(path, cal=cal, score=score, **data)
            print(
                tag,
                round(loss[-1], 4),
                audit.get("threshold"),
                round(time.time() - t, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
