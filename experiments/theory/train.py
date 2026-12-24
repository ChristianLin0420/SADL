"""Archive transfer test with joint training and fixed comparisons."""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
from experiments.isolation.identify import OLD, SEEDS, simulate
from experiments.linear_dynamics.runner import EnsembleWorldModel, _clip_independently
from experiments.preservation.bank import receipt
from mh_peira_svreg import SVRegLoss
from mh_peira_svreg.residual_peira import ResidualH1
from mh_peira_svreg.residual_projection import action_history
from mh_peira_svreg.theory import (
    residual_fold,
    inputs,
    plane,
    moments,
    operator,
    energy,
)

E = Path("docs/mh_peira/conditional/theory/evidence")
methods = "SV H1 scalar CPA SV+H H1+H scalar+H CPA+H CPA+shuffle CPA+oracle inverse bilinear quadratic SG".split()
radii = np.load(OLD / "scarce_11200.npz")["radius"]
steps = 800


def identify(gen, seed, case, audit):
    fit = residual_fold(gen(401, 128))
    folds = [gen(o, 256) for o in (402, 403)]
    xys = [inputs(d, fit) for d in folds]
    (t, f), (u, g) = [moments(*q) for q in xys]
    l, r = [moments(x, y, np.roll(a, 128, 0))[0] for x, y, a in xys]
    m = folds[0]["mixing"].astype(float)
    q = (m[:, :2] - m[:, 2:4]) / np.sqrt(2)
    # Pull directions in whitened coordinates back to input linear forms.
    w = fit[0]
    hs = dict(
        H=w @ operator(t, u) @ w.T,
        shuffle=w @ operator(l, r) @ w.T,
        same=w @ operator(t, t) @ w.T,
        oracle=q @ q.T,
        first=w @ (f.T @ g + g.T @ f) @ w.T / 2,
    )
    for name, h in hs.items():
        v, gap = plane(h)
        overlap = lambda b: np.square(v.T @ b).sum() / 2
        audit.append(
            dict(
                seed=seed,
                case=case,
                method=name,
                arm=overlap(m[:, :2]),
                obj=overlap(m[:, 2:4]),
                relative=overlap(q),
                gap=gap,
                magnitude=np.linalg.norm(h),
                contact=folds[0]["contacts"].mean(),
            )
        )
    target = np.concatenate(
        [(y[:, :, None] * a[:, None]).reshape(256, 128, 16) for x, y, a in xys]
    )
    return folds, hs, target


def probes(seed, model, step, data, rows):
    w = model.encoder.detach().cpu().numpy().astype(float)
    (x, a), (y, b) = data
    for name, v in zip(methods, w):
        z = x @ v.T
        pred = (
            np.c_[y @ v.T, np.ones(len(y))]
            @ np.linalg.lstsq(np.c_[z, np.ones(len(x))], a, rcond=None)[0]
        )
        scores = 1 - ((pred - b) ** 2).mean(0) / b.var(0)
        rows.append(
            dict(
                seed=seed,
                step=step,
                method=name,
                arm=scores[:2].mean(),
                obj=scores[2:].mean(),
                condition=np.linalg.cond(v),
            )
        )


def train(i, seed, rows, audit):
    gen = lambda o, n: simulate(seed, "scarce", radii[i], o, n)
    folds, hs, target = identify(gen, seed, "scarce", audit)
    probe = [
        (
            d["observations"].reshape(-1, 32).astype(float),
            d["states"].reshape(-1, 8)[:, :4].astype(float),
        )
        for d in (gen(404, 64), gen(405, 64))
    ]
    count = len(methods)
    model = EnsembleWorldModel(
        [dict(train=folds[0])] * count, [seed] * count, 4, "biased"
    )
    m = folds[0]["mixing"]
    init = np.r_[m[:, :2].T, np.sqrt(0.99) * m[:, 4:6].T + 0.1 * m[:, 2:4].T]
    with torch.no_grad():
        model.encoder.copy_(torch.tensor(init))
    for name, shape in [("inv", (8, 2)), ("mod", (8, 4)), ("quad", (16, 16))]:
        model.register_parameter(name, torch.nn.Parameter(torch.zeros(count, *shape)))
    model.cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    sv = SVRegLoss(64)
    h1 = ResidualH1(4, replicas=count, total_steps=steps, full_rank=True).cuda()
    ten = lambda a: torch.as_tensor(a, device="cuda", dtype=torch.float32)
    mask = lambda fn: ten([float(fn(n)) for n in methods])
    h1.fraction = mask(
        lambda n: 1 if n.startswith("CPA") else 0.19 if n.startswith("scalar") else 0
    ).double()[:, None, None]
    aligned = mask(lambda n: not n.startswith("SV") and n != "SG")
    sg, inv, mod, quad = [
        mask(lambda n: n == name) for name in ("SG", "inverse", "bilinear", "quadratic")
    ]
    signal = ten(
        np.stack(
            [
                (
                    hs[n.split("+")[1]] / np.linalg.norm(hs[n.split("+")[1]])
                    if "+" in n
                    else np.zeros((32, 32))
                )
                for n in methods
            ]
        )
    )
    obs, act = [
        ten(np.concatenate([d[k] for d in folds])) for k in ("observations", "actions")
    ]
    target = ten(target)
    rng = np.random.default_rng(seed + 88000)
    ep = rng.integers(512, size=(steps, 24, 1))
    start = rng.integers(103, size=(steps, 24, 1))
    directions = torch.nn.functional.normalize(
        ten(rng.normal(size=(steps, 4, 64))), dim=1
    )
    for j in range(steps + 1):
        if j in {0, 25, 100, 200, 400, 800}:
            probes(seed, model, j, probe, rows)
        if j == steps:
            break
        e = torch.as_tensor(ep[j], device="cuda")
        t = torch.as_tensor(start[j], device="cuda") + torch.arange(27, device="cuda")
        a = act[e, t[:, :-1]].expand(count, -1, -1, -1)
        z = model.encode(obs[e, t[:, 10:]].expand(count, -1, -1, -1))
        x, y, b = z[:, :, :-1], z[:, :, 1:], a[:, :, 10:]
        pred = model.predict(z, b)
        lin = lambda f, w: torch.einsum("rbti,rij->rbtj", f, w)
        outer = lambda x, y: (x.unsqueeze(-1) * y.unsqueeze(-2)).flatten(-2)
        pred = pred + mod[:, None, None, None] * lin(outer(x, b), model.mod)
        mse = lambda a: a.square().mean((1, 2, 3))
        loss = mse(pred - torch.where(sg[:, None, None, None].bool(), y.detach(), y))
        loss += (1 - sg) * sv(z, directions=directions[j].expand(count, -1, -1))
        loss += 0.1 * aligned * h1(z, action_history(a, 10))["loss"]
        loss += 0.1 * (
            energy(model.encoder, signal)
            + inv * mse(lin(torch.cat([x, y], -1), model.inv) - b)
            + quad * mse(lin(outer(x, x), model.quad) - target[e, t[:, 10:-1]])
        )
        if not torch.isfinite(loss).all():
            raise ValueError((seed, j))
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        _clip_independently(model)
        opt.step()
    np.savez_compressed(
        E / "weights" / f"{seed}.npz",
        **{k: v.detach().cpu().numpy() for k, v in model.named_parameters()},
        signal=signal.cpu().numpy(),
    )
    for case in ("none", "always", "gain", "slow"):
        identify(lambda o, n: simulate(seed, case, radii[i], o, n), seed, case, audit)


if __name__ == "__main__":
    (E / "weights").mkdir(parents=True, exist_ok=True)
    (E / "device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    rows, audit = [], []
    tic = time.time()
    for i, s in enumerate(SEEDS):
        train(i, s, rows, audit)
        pd.DataFrame(rows).to_csv(E / "learning.csv", index=False)
        pd.DataFrame(audit).to_csv(E / "operator.csv", index=False)
        print(s, time.time() - tic, torch.cuda.max_memory_allocated())
