"""Fixed development comparison with action-only observable arm teacher."""

import numpy as np
import torch
import pandas as pd
import json, time
from pathlib import Path
from experiments.theory.train import (
    probes as old_probes,
    radii,
    SEEDS,
    simulate,
    receipt,
    EnsembleWorldModel,
    _clip_independently,
    SVRegLoss,
    action_history,
)
from mh_peira_svreg.theory import (
    residual_fold,
    inputs,
    moments,
    operator,
    plane,
    energy,
)
from mh_peira_svreg.direction import (
    contrast,
    projector,
    proposals,
    retract,
    MatrixH1,
    safe,
    spectral,
)

E = Path("docs/mh_peira/conditional/direction/evidence")
names = "H1 uniform scalar hard budget spectral raw empirical strict sham reverse oracle additive".split()
methods = [p + n for p in ("free_", "fixed_") for n in names]
steps = 800


def design(s, k=4):
    gen = lambda o, n: simulate(s, "scarce", radii[s - 11200], o, n)
    d = gen(501, 128)
    fit = residual_fold(d)
    m = d["mixing"].astype(float)
    x = d["observations"][:, 1:].reshape(-1, 32).astype(float)
    act = d["actions"].reshape(-1, 2)
    a = np.linalg.qr(x.T @ act)[0]
    off = np.eye(32) - projector(a)
    comp = np.linalg.eigh(off @ x.T @ x @ off)[1][:, -(k - 2) :]
    init = np.c_[a, comp].T
    ts = [moments(*inputs(gen(o, 256), fit))[0] for o in range(502, 506)]
    hs = [fit[0] @ operator(ts[i], ts[i + 1]) @ fit[0].T for i in [0, 2]]
    h = sum(hs) / 2

    def planes(h):
        v, gap = plane(off @ h @ off)
        rest = off - projector(v)
        f = projector(
            np.linalg.eigh(rest @ projector(comp) @ rest)[1][:, -min(2, k - 2) :]
        )
        return f, projector(v), gap

    def history(o):
        q = gen(o, 128)
        obs = q["observations"].astype(float)
        hist = (
            np.concatenate([q["actions"][:, j : j + 118] for j in range(10)], -1)
            .reshape(-1, 20)
            .astype(float)
        )
        return [
            z.reshape(-1, 32).T @ hist / len(hist) for z in (obs[:, 10:-1], obs[:, 11:])
        ]

    pairs = [history(o) for o in [506, 507]]
    g1, g2 = [contrast(*pair, *planes(mat)[:2]) for pair, mat in zip(pairs, hs)]
    radius = np.linalg.norm(g1 - g2) / 2
    j, l = np.mean(pairs, 0)
    f, v, gap = planes(h)
    masks, margin = proposals(j, l, projector(a), f, v, radius)
    spread = np.linalg.norm(off @ (hs[0] - hs[1]) @ off, 2) / 2
    # The archive lacks an arm-error bound and a profiled saddle-node model.
    masks.update(
        H1=np.zeros((20, 20)),
        uniform=np.eye(20),
        scalar=0.1 * np.eye(20),
        empirical=safe(
            masks["raw"], gap=gap, error=spread, lower=margin, required=0, anchored=True
        ),
        strict=safe(
            masks["raw"],
            gap=gap,
            error=np.inf,
            lower=margin,
            required=np.inf,
            anchored=False,
        ),
        oracle=spectral(contrast(j, l, projector(m[:, 4:]), projector(m[:, 2:4]))),
        additive=np.eye(20),
    )
    audit = dict(
        seed=s,
        k=k,
        anchor=np.square(a.T @ m[:, :2]).sum() / 2,
        obj=np.trace(v @ projector(m[:, 2:4])) / 2,
        spread=spread,
        gap=gap,
        margin=margin,
        radius=radius,
        emp=masks["empirical"].trace(),
        raw=masks["raw"].trace(),
        strict=masks["strict"].trace(),
    )
    return init, masks, h / np.linalg.norm(h), audit, gen


def group(seeds, k, rows, audit):
    labels = (
        methods
        if k == 4
        else [
            "fixed_" + name for name in ["H1", "spectral", "raw", "empirical", "strict"]
        ]
    )
    count = len(labels)
    n = len(seeds) * count
    ten = lambda v: torch.as_tensor(np.array(v), device="cuda", dtype=torch.float32)
    init, mask, hs, ds, probe = [], [], [], [], []
    for s in seeds:
        v, mat, h, diag, gen = design(s, k)
        init.extend([v] * count)
        mask.extend([mat[key.split("_")[1]] for key in labels])
        hs.extend(
            [h if key.endswith("additive") else np.zeros_like(h) for key in labels]
        )
        audit.append(diag)
        folds = [gen(o, 256) for o in (508, 509)]
        ds.append(
            dict(
                train={
                    key: np.concatenate([f[key] for f in folds])
                    for key in ["observations", "actions"]
                }
                | {"mixing": folds[0]["mixing"]}
            )
        )
        probe.append(
            [
                (
                    d["observations"].reshape(-1, 32).astype(float),
                    d["states"].reshape(-1, 8)[:, :4].astype(float),
                )
                for d in (gen(510, 64), gen(511, 64))
            ]
        )
    model = EnsembleWorldModel(
        [d for d in ds for _ in labels], np.repeat(seeds, count).tolist(), k, "biased"
    ).cuda()
    startw = ten(init)
    with torch.no_grad():
        model.encoder.copy_(startw)
    fixed = torch.tensor(
        [key.startswith("fixed") for s in seeds for key in labels], device="cuda"
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    sv = SVRegLoss(64)
    peira = MatrixH1(k, ten(mask), steps).cuda()
    H = ten(hs)
    obs, act = [
        ten([d["train"][key] for d in ds]) for key in ("observations", "actions")
    ]
    rng = [np.random.default_rng(s + 88000) for s in seeds]
    index = torch.arange(len(seeds), device="cuda")[:, None, None]
    draw = lambda fn: torch.tensor(np.stack([fn(r) for r in rng]), device="cuda")
    ep = draw(lambda r: r.integers(512, size=(steps, 24, 1)))
    start = draw(lambda r: r.integers(103, size=(steps, 24, 1)))
    dirs = torch.nn.functional.normalize(
        draw(lambda r: r.normal(size=(steps, k, 64))).float(), dim=2
    )
    clock = torch.arange(27, device="cuda")
    repeat = lambda x: x.repeat_interleave(count, 0)
    for step in range(steps + 1):
        if step in (0, 100, 200, 400, 800):
            weights = model.encoder.detach().cpu().numpy().astype(float)
            for i, s in enumerate(seeds):
                (x, y), (a, b) = probe[i]
                for key, w in zip(labels, weights[i * count :]):
                    reg = np.linalg.lstsq(
                        np.c_[x @ w.T, np.ones(len(x))], y, rcond=None
                    )[0]
                    score = 1 - ((np.c_[a @ w.T, np.ones(len(a))] @ reg - b) ** 2).mean(
                        0
                    ) / b.var(0)
                    rows.append(
                        dict(
                            seed=s,
                            k=k,
                            method=key,
                            step=step,
                            arm=score[:2].mean(),
                            obj=score[2:].mean(),
                            cond=np.linalg.cond(w),
                            anchor_drift=np.linalg.norm(w[:2] - init[i * count][:2]),
                            min_sv=np.linalg.svd(w, compute_uv=False).min(),
                        )
                    )
        if step == steps:
            break
        e, t = ep[:, step], start[:, step] + clock
        z = model.encode(repeat(obs[index, e, t[:, :, 10:]]))
        cmd = repeat(act[index, e, t[:, :, :-1]])
        loss = (model.predict(z, cmd[:, :, 10:]) - z[:, :, 1:]).square().mean((1, 2, 3))
        loss += sv(z, directions=repeat(dirs[:, step]))
        loss += 0.1 * peira(z, action_history(cmd, 10))
        if k == 4:
            loss += 0.1 * energy(model.encoder, H)
        if not torch.isfinite(loss).all():
            raise ArithmeticError(step)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        _clip_independently(model)
        opt.step()
        with torch.no_grad():
            w = model.encoder
            w[fixed] = retract(w[fixed], startw[fixed, :2])
    for i, s in enumerate(seeds):
        arr = {
            key: v.detach().cpu().numpy()[i * count : (i + 1) * count]
            for key, v in model.named_parameters()
        }
        np.savez_compressed(
            E / "weights" / f"{k}_{s}.npz",
            **arr,
            mask=mask[i * count : (i + 1) * count],
            methods=labels,
        )


if __name__ == "__main__":
    (E / "weights").mkdir(parents=True, exist_ok=True)
    (E / "device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    tic = time.time()
    rows, audit = [], []
    for k in (4, 3, 6):
        for i in range(0, 16, 4):
            group(list(SEEDS)[i : i + 4], k, rows, audit)
            pd.DataFrame(rows).to_csv(E / "learning.csv", index=False)
            pd.DataFrame(audit).to_csv(E / "archive_selector.csv", index=False)
            print(k, i, time.time() - tic, torch.cuda.max_memory_allocated())
