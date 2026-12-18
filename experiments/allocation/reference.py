"""Exact anchor pilot. No test access."""

import copy
from pathlib import Path
import numpy as np
import torch
from experiments.preservation.study import (
    receipt,
    arrays,
    stream,
    fit,
    select_anchor,
    EnsembleWorldModel,
    action_history,
    readout,
    write_json,
    MHPEIRALoss,
    ResidualH1,
    SVRegLoss,
    _clip_independently,
)
from mh_peira_svreg.allocation import Slots
from .samples import dataset, ceilings


def exactfit(m, opt, method, x, a, draw, steps, slots, log, grid):
    n, k = m.encoder.shape[:2]
    cpa = method == "ExactCPA"
    aux = (
        ResidualH1(k, replicas=n, full_rank=True, total_steps=steps)
        if cpa
        else MHPEIRALoss(k, replicas=n, horizons=(1,), total_steps=steps)
    ).cuda()
    sv = SVRegLoss(64)
    rows, start, s = draw
    gen = torch.Generator(device="cuda").manual_seed(s)
    idx = torch.arange(n, device="cuda")[:, None, None]
    t = torch.arange(27, device="cuda")
    for i in range(steps + 1):
        if i in grid:
            log(i, m)
        if i == steps:
            break
        ix = start[i] + t
        act = a[idx, rows[i], ix[..., :-1]]
        obs = x[idx, rows[i], ix[..., 10:]]
        w = slots.exact(m.encoder.mT)
        z = obs @ w[:, None]
        v = obs @ slots.residual(w)[:, None]
        loss = (m.predict(z, act[..., 10:, :]) - z[:, :, 1:]).square().mean(
            (1, 2, 3)
        ) + sv(z, generator=gen)
        out = aux(v, action_history(act, 10)) if cpa else aux(v)
        loss = loss + 0.1 * out["loss"]
        if not torch.isfinite(loss).all():
            raise FloatingPointError(method)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        _clip_independently(m)
        opt.step()
        with torch.no_grad():
            m.encoder.copy_(slots.exact(m.encoder.mT).mT)


def main():
    dev = receipt()
    seeds = list(range(7000, 7016))
    ds = [dataset((s, "scarce", "validation")) for s in seeds]
    x, a = [arrays(ds, "train", key) for key in ("observations", "actions")]
    m = EnsembleWorldModel(ds, seeds, 3, "biased").cuda()
    opt = torch.optim.Adam(m.parameters(), lr=0.003)
    fit(m, opt, "H1", x, a, stream(seeds, 24, 150, 719000), 150)
    state, adam = copy.deepcopy(m.state_dict()), copy.deepcopy(opt.state_dict())
    w = state["encoder"].mT.double()
    h = action_history(a, 10)
    anchor = select_anchor(x[:, :, 10:-1].double() @ w[:, None], h, seeds)
    slots = Slots(x[:, :, 10:], h, w, anchor.selected)
    caps, support = zip(
        *(
            ceilings(d, "validation", u, r)
            for d, u, r in zip(ds, slots.target.cpu().numpy(), slots.rank.tolist())
        )
    )
    res = dict(device=dev, seeds=seeds, rank=slots.rank.tolist(), exact_cap=list(caps))
    draw = stream(seeds, 24, 2250, 748000)
    for name in ("H1", "ExactH1", "ExactCPA"):
        m.load_state_dict(state)
        opt.load_state_dict(copy.deepcopy(adam))
        curves = []

        @torch.no_grad()
        def log(i, m):
            r = readout(m.encoder.mT, ds, "validation")
            curves.append(
                dict(
                    step=i,
                    arm=r[:, 0].tolist(),
                    obj=r[:, 1].tolist(),
                    **{
                        k: v.tolist()
                        for k, v in slots.diagnostics(m.encoder.mT).items()
                    }
                )
            )

        grid = (0, 10, 50, 150, 300, 450)
        if name == "H1":
            fit(m, opt, name, x, a, draw, 450, log=log, grid=grid)
        else:
            exactfit(m, opt, name, x, a, draw, 450, slots, log, grid)
        res[name] = curves
        print(name, {k: np.mean(v) for k, v in curves[-1].items()}, flush=True)
    floor = np.mean(res["H1"][-1]["arm"]) - 0.05
    cap = np.min(np.mean(support, 0) - np.linspace(0, 4, 4001) * floor)
    ref = np.mean(res["H1"][-1]["obj"])
    res.update(floor=floor, cap=cap, exact_room=np.mean(caps) - ref, room=cap - ref)
    print("headroom", res["exact_room"], res["room"], flush=True)
    write_json(Path("../reference.json"), res)


if __name__ == "__main__":
    main()
