"""Common-prefix and post-loss experiments on a single verified accelerator."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from experiments.conditional.contact import data, measure, CASES
from experiments.conditional.restart import restore
from experiments.linear_dynamics.runner import (
    EnsembleWorldModel,
    _clip_independently,
    write_json,
)
from experiments.linear_dynamics.run_final_gate import state_model_hash
from mh_peira_svreg import MHPEIRALoss, SVRegLoss
from mh_peira_svreg.residual_peira import ResidualH1
from mh_peira_svreg.residual_projection import action_history
from mh_peira_svreg.preservation import Preservation, select_anchor
from .bank import receipt

PROTECTED = ("KeepH1", "KeepCPA", "KeepShuffle", "Random", "All")
CORE = ("H1", "CPA", "KeepH1", "KeepCPA", "KeepShuffle", "SV")
FULL = CORE + ("Random", "All", "Slow", "MH", "Shuffle", "ExtraH1")
GRID = (0, 5, 10, 20, 30, 40, 50, 75, 100, 600)


def arrays(ds, part, key):
    return torch.as_tensor(np.stack([d[part][key] for d in ds]), device="cuda")


@torch.no_grad()
def readout(w, ds, part):
    x, y = [
        arrays(ds, part, k).flatten(1, 2).double() for k in ("observations", "states")
    ]
    a = x @ w.double()
    b = arrays(ds, "probe_fit", "observations").flatten(1, 2).double() @ w.double()
    f = arrays(ds, "probe_fit", "states").flatten(1, 2).double()
    return scores(b, f, a, y)


def scores(b, f, a, y):
    x = b - b.mean(1, keepdim=True)
    sd = x.std(1, keepdim=True, correction=0).clamp_min(1e-8)
    x = x / sd
    beta = torch.linalg.solve(
        x.mT @ x + 1e-3 * torch.eye(b.shape[-1], device=b.device, dtype=b.dtype),
        x.mT @ (f - f.mean(1, keepdim=True)),
    )
    res = (a - b.mean(1, keepdim=True)) / sd @ beta + f.mean(1, keepdim=True) - y
    r = 1 - res.square().sum(1) / (y - y.mean(1, keepdim=True)).square().sum(1)
    return torch.stack([r[:, :2].mean(1), r[:, 2:4].mean(1)], 1).cpu().numpy()


@torch.no_grad()
def diagnostic(anchor, w, ds, part):
    # B is a post-hoc teacher-to-arm decoder fit on the separate probe fold.
    x, y = [
        arrays(ds, part, k).flatten(1, 2).double() for k in ("observations", "states")
    ]
    b, f = [
        arrays(ds, "probe_fit", k).flatten(1, 2).double()
        for k in ("observations", "states")
    ]
    u = (b - anchor.mean) @ anchor.target
    avg = u.mean(1, keepdim=True)
    centered = u - avg
    mu = f[:, :, :2].mean(1, keepdim=True)
    scale = y[:, :, :2].std(1, keepdim=True, correction=0)
    B = torch.linalg.solve(
        centered.mT @ centered
        + 1e-3 * torch.eye(u.shape[-1], device=w.device, dtype=u.dtype),
        centered.mT @ ((f[:, :, :2] - mu) / scale),
    )
    actual = (y[:, :, :2] - mu) / scale
    true = ((x - anchor.mean) @ anchor.target - avg) @ B
    pred = true - (x - anchor.mean) @ anchor.residual_map(w.double()) @ B
    delta = (true - actual).square().mean((1, 2))
    err = (pred - actual).square().mean((1, 2))
    eps = anchor(w, x)[1]
    bound = (delta.sqrt() + (eps * B.square().sum((1, 2)) / 2).sqrt()).square()
    assert (err <= bound + 1e-8).all()
    return torch.stack((eps, 1 - delta, 1 - err, 1 - bound), 1).cpu().numpy()


def stream(seeds, size, steps, init):
    g = torch.Generator(device="cuda").manual_seed(init)
    rows = torch.randint(32, (steps, len(seeds), size, 1), device="cuda", generator=g)
    start = torch.randint(103, rows.shape, device="cuda", generator=g)
    return rows, start, init + 1


def fit(m, opt, method, x, a, draw, steps, anchor=None, log=None, grid=()):
    k = m.encoder.size(1)
    n = len(x)
    cpa = method in ("CPA", "KeepCPA", "KeepShuffle", "Shuffle", "Random", "All")
    loss_fn = (
        ResidualH1(k, replicas=n, full_rank=True, total_steps=steps)
        if cpa
        else MHPEIRALoss(
            k,
            replicas=n,
            horizons=(1, 2, 4, 8) if method == "MH" else (1,),
            total_steps=steps,
        )
    ).cuda()
    sv = SVRegLoss(64)
    index = torch.arange(n, device="cuda")[:, None, None]
    rows, start, s = draw
    gen = torch.Generator(device="cuda").manual_seed(s)
    t = torch.arange(27, device="cuda")
    counted = torch.zeros(n, device="cuda")
    speed = 0
    timer = time.perf_counter()
    for i in range(steps + 1):
        if i in grid:
            torch.cuda.synchronize()
            speed += time.perf_counter() - timer
            log(i, m)
            timer = time.perf_counter()
        if i == steps:
            break
        ix = start[i] + t
        act = a[index, rows[i], ix[..., :-1]]
        z = m.encode(x[index, rows[i], ix[..., 10:]])
        loss = (m.predict(z, act[..., 10:, :]) - z[:, :, 1:]).square().mean(
            (1, 2, 3)
        ) + sv(z, generator=gen)
        if cpa:
            h = action_history(act, 10)
            loss = (
                loss
                + 0.1
                * loss_fn(
                    z, h.roll(1, 1) if method in ("KeepShuffle", "Shuffle") else h
                )["loss"]
            )
        elif method == "Slow":
            b = z[..., -1:]
            loss = loss + b.diff(dim=2).square().mean((1, 2, 3)) / (
                2 * b.var((1, 2, 3), correction=0) + 1e-8
            )
        elif method != "SV":
            loss = loss + 0.1 * loss_fn(z)["loss"]
        if anchor is not None:
            penalty, err = anchor(m.encoder.mT)
            loss = loss + penalty
            counted += (err > anchor.settings[0]).float()
        if not torch.isfinite(loss).all():
            raise FloatingPointError((method, i))
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        _clip_independently(m)
        opt.step()
        if anchor is not None:
            anchor.update(err)
    torch.cuda.synchronize()
    return speed + time.perf_counter() - timer, (counted / steps).tolist()


def run(args):
    path = args.root
    path.mkdir(exist_ok=True, parents=True)
    device = receipt()
    rescue = args.case in ("archive", "fresh")
    pilot = args.case == "pilot"
    part = "validation" if pilot else "test"
    case = "scarce" if pilot else args.case
    if rescue:
        seeds, ds, state, adam, bank = restore(
            args.bank, expected=68 if case == "archive" else None
        )
        k, init, size, steps, grid = 4, "biased", 64, 600, GRID
        prefix = 0
    else:
        seeds = list(range(5400, 5408) if pilot else range(5500, 5500 + args.n))
        ds = [data(s, case, part) for s in seeds]
        k, _, _, _, init = CASES[case]
        bank = None
        size, steps, grid = 24, 450, (0, 50, 150, 300, 450)
    x, a = [arrays(ds, "train", key) for key in ("observations", "actions")]
    if not rescue:
        m = EnsembleWorldModel(ds, seeds, k, init).cuda()
        opt = torch.optim.Adam(m.parameters(), lr=0.003)
        prefix, _ = fit(
            m, opt, "H1", x, a, stream(seeds, size, 150, 712000 + seeds[0]), 150
        )
        state, adam = copy.deepcopy(m.state_dict()), copy.deepcopy(opt.state_dict())
    first = state_model_hash(state)
    teacher = state["encoder"].to(x).mT
    torch.cuda.synchronize()
    clock = time.perf_counter()
    anchor = select_anchor(
        (x[:, :, 10:-1].double() @ teacher[:, None].double()),
        action_history(a, 10),
        seeds,
    )
    torch.cuda.synchronize()
    setup = time.perf_counter() - clock
    ranks = anchor.mask.sum(1).tolist()
    print(case, len(seeds), "rank", np.bincount(ranks), flush=True)
    draw = stream(seeds, size, steps * 5, 741000 + seeds[0])
    methods = CORE if case != "scarce" or rescue else FULL
    treatments = [(name, args.eps) for name in methods]
    if pilot:
        treatments = [("H1", 0.0), ("CPA", 0.0)] + [
            (m, e)
            for e in (0.01, 0.03, 0.07)
            for m in ("KeepCPA", "KeepH1", "KeepShuffle")
        ]
    base = dict(
        device=device,
        seeds=seeds,
        bank=bank,
        teacher=first,
        case=args.case,
        rank=ranks,
        scores=anchor.correlation.tolist(),
        cutoff=anchor.cutoff.tolist(),
        prefix_s=prefix,
        anchor_s=setup,
        split=part,
    )
    write_json(path / "receipt.json", base)
    times = {}
    for method, eps in treatments:
        tag = method + ("_" + str(eps) if pilot else "")
        dest = path / (tag + ".json")
        slow = method == "Slow"
        m = EnsembleWorldModel(ds, seeds, k, init, gate=0.1 if slow else None).cuda()
        m.load_state_dict(state, strict=not slow)
        params = [p for name, p in m.named_parameters() if name != "gate"]
        opt = torch.optim.Adam(params, lr=0.003)
        opt.load_state_dict(copy.deepcopy(adam))
        opt.param_groups[0]["lr"] = 0.003
        if slow:
            opt.add_param_group(dict(params=[m.gate], lr=0.003))
        assert (
            state_model_hash({k: v for k, v in m.state_dict().items() if k != "gate"})
            == first
        )
        transform = {"Random": anchor.random, "All": anchor.all_scores}.get(
            method, anchor.selected
        )
        guard = Preservation(x, teacher.double() @ transform, eps)
        active = method in PROTECTED
        curves = []

        @torch.no_grad()
        def log(i, model):
            scores = readout(model.encoder.mT, ds, "validation" if rescue else part)
            train_err = guard(model.encoder.mT)[1].tolist()
            curves.append(
                dict(
                    step=i,
                    arm=scores[:, 0].tolist(),
                    obj=scores[:, 1].tolist(),
                    error=train_err,
                    dual=guard.dual.tolist(),
                )
            )

        length = steps
        if method == "ExtraH1":
            length = int(
                np.clip(
                    round(steps * (times["KeepCPA"] + setup) / times["H1"]),
                    steps,
                    5 * steps,
                )
            )
        torch.cuda.reset_peak_memory_stats()
        elapsed, violation = fit(
            m,
            opt,
            method,
            x,
            a,
            draw,
            length,
            guard if active else None,
            log,
            grid if length == steps else (0, length),
        )
        times[method] = elapsed
        peak = torch.cuda.max_memory_allocated() / 2**20
        diag = diagnostic(guard, m.encoder.mT, ds, part)
        metrics = measure(m, ds, part, "cuda")
        for row, v in zip(metrics, diag):
            row.update(
                zip(("heldout", "teacher_arm", "composed_arm", "certificate"), v)
            )
        write_json(
            dest,
            dict(
                start=first,
                method=method,
                epsilon=eps,
                seconds=elapsed,
                steps=length,
                peak_mib=peak,
                violation=violation,
                curves=curves,
                metrics=metrics,
            ),
        )
        np.save(path / (tag + ".npy"), m.encoder.detach().cpu().numpy())
        print(
            case,
            tag,
            "arm obj joint err",
            np.array(
                [
                    [r[key] for r in metrics]
                    for key in ["arm", "obj", "joint", "heldout"]
                ]
            )
            .mean(1)
            .round(4),
            round(elapsed, 2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "case",
        choices=["pilot", "scarce", "joint", "easy", "background", "archive", "fresh"],
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--eps", type=float, default=0.03)
    parser.add_argument("--n", type=int, default=40)
    run(parser.parse_args())
