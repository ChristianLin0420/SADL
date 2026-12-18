"""Fresh allocations, calibrated constraints, and diagnostic bank replay."""

import argparse
import copy
from pathlib import Path
import time

import torch
import numpy as np
from experiments.preservation.study import (
    receipt,
    arrays,
    stream,
    fit,
    select_anchor,
    EnsembleWorldModel,
    action_history,
    measure,
    readout,
    write_json,
    MHPEIRALoss,
    ResidualH1,
    SVRegLoss,
    _clip_independently,
    state_model_hash,
    restore,
    GRID,
    CASES,
)
from mh_peira_svreg.allocation import Slots, CrossFit, CheckedAdam, choose
from mh_peira_svreg.spectral_probes import heldout_r2
from .samples import dataset, sample
from .reference import exactfit

BASE = ["H1", "CPA", "Shuffle", "SV", "Slow", "MH", "Light03", "Light06"]
DUAL = [
    "DualH1",
    "DualCPA",
    "DualResCPA",
    "DualShuffle",
    "DualTightH1",
    "DualTightCPA",
    "DualTightResCPA",
    "DualTightShuffle",
]
CHECK = [
    "CheckH1",
    "CheckCPA",
    "CheckResH1",
    "CheckResCPA",
    "CheckShuffle",
    "CheckResShuffle",
]
OTHER = ["ExactH1", "ExactCPA", "All", "Random", "Fixed2", "ExtraH1"]
PILOT = [
    "H1",
    "CheckCPA",
    "CheckResCPA",
    "CheckResH1",
    "All",
    "CPA",
    "Light03",
    "Light06",
    "CheckH1",
    "DualCPA",
]
GRID_MAIN = (0, 10, 50, 150, 300, 450)


def train(m, opt, method, x, a, draw, steps, guard, slots, log, grid):
    n, k = m.encoder.shape[:2]
    checked = method.startswith("Check") or method in ("All", "Random", "Fixed2")
    dual = method.startswith("Dual")
    cpa = not method.endswith("H1")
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
    solver = CheckedAdam(m, opt, guard) if checked else None
    counts = x.new_zeros(n)
    for i in range(steps + 1):
        if i in grid:
            log(i, m)
        if i == steps:
            break
        ix = start[i] + t
        act = a[idx, rows[i], ix[..., :-1]]
        obs = x[idx, rows[i], ix[..., 10:]]
        z = m.encode(obs)
        v = obs @ slots.residual(m.encoder.mT)[:, None] if "Res" in method else z
        loss = (m.predict(z, act[..., 10:, :]) - z[:, :, 1:]).square().mean(
            (1, 2, 3)
        ) + sv(z, generator=gen)
        if checked:
            old = (aux.sigma.clone(), aux.noise.clone())
        if cpa:
            h = action_history(act, 10)
            out = aux(v, h.roll(1, 1) if "Shuffle" in method else h)
        else:
            out = aux(v)
        loss = loss + {"Light03": 0.03, "Light06": 0.06}.get(method, 0.1) * out["loss"]
        if dual:
            err = guard.errors(m.encoder.mT)
            loss = loss + guard.penalty(err)
            counts += (err.max(1).values > guard.eps).float()
        if not torch.isfinite(loss).all():
            raise FloatingPointError(method)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        _clip_independently(m)
        if checked:
            ok = solver.step()
            # Schedule follows the sampled batch clock. Roll back rejected EMA values.
            for buf, before in zip((aux.sigma, aux.noise), old):
                buf[0].copy_(choose(ok, buf[0], before[0]))
        else:
            opt.step()
            if dual:
                guard.update(err)
    info = dict(dual_exceed=(counts / steps).tolist())
    if checked:
        for j, key in enumerate(
            [
                "project",
                "backtrack",
                "reject",
                "step_fraction",
                "relative_move",
                "max_train",
            ]
        ):
            info[key] = (solver.stats[:, j] / (steps if j < 5 else 1)).tolist()
        assert max(info["max_train"]) <= guard.eps
        info["stalled"] = [int(v >= 0.05) for v in info["reject"]]
    return info


@torch.no_grad()
def stratify(m, ds, part):
    z = m.encode(arrays(ds, part, "observations"))
    f = m.encode(arrays(ds, "probe_fit", "observations")).cpu().numpy()
    a = arrays(ds, part, "actions")
    u = z[:, :, :-5]
    for t in range(5):
        u = m.predict(torch.cat([u, u[:, :, -1:]], 2), a[:, :, t : t + u.size(2)])
    rows = []
    for d, latent_fit, p in zip(ds, f, u.cpu().numpy()):
        sel = np.lib.stride_tricks.sliding_window_view(
            d[part]["contacts"], 5, axis=1
        ).any(-1)
        y = d[part]["states"][:, 5:, 2:4]
        row = dict(contact_n=int(sel.sum()))
        for flag, mask in [("hit", sel), ("miss", ~sel)]:
            if mask.sum() > 1:
                row[flag] = heldout_r2(
                    latent_fit.reshape(-1, latent_fit.shape[-1]),
                    d["probe_fit"]["states"].reshape(-1, 8)[:, 2:4],
                    p[mask],
                    y[mask],
                )
        rows.append(row)
    return rows


def run(args):
    case = args.case
    path = args.out / case
    path.mkdir(exist_ok=True, parents=True)
    device = receipt()
    donor = case in ("archive", "fresh")
    pilot = case in ("pilot", "cal", "buffered")
    part = "validation" if pilot else "test"
    task = "scarce" if pilot else case
    if donor:
        seeds, ds, state, adam, bank = restore(
            args.bank, expected=68 if case == "archive" else 40
        )
        k, init, size, steps, grid = 4, "biased", 64, 600, GRID
        for s, d in zip(seeds, ds):
            d["guards"] = sample(d, s, "joint", 14, 64)
    else:
        first, n = dict(pilot=(7000, 16), buffered=(7000, 16), cal=(8100, 32)).get(
            case, (7200, args.n)
        )
        seeds = list(range(first, first + n))
        ds = [dataset((s, task, part)) for s in seeds]
        k, _, _, _, init = CASES[task]
        bank = None
        size, steps, grid = 24, 450, GRID_MAIN
    print(case, len(ds), "data ready", flush=True)
    x, a = [arrays(ds, "train", key) for key in ("observations", "actions")]
    gx = arrays(ds, "guards", "observations")
    if not donor:
        m = EnsembleWorldModel(ds, seeds, k, init).cuda()
        opt = torch.optim.Adam(m.parameters(), lr=0.003)
        fit(m, opt, "H1", x, a, stream(seeds, size, 150, 712000 + seeds[0]), 150)
        state, adam = copy.deepcopy(m.state_dict()), copy.deepcopy(opt.state_dict())
    first = state_model_hash(state)
    w = state["encoder"].to(x).mT.double()
    h = action_history(a, 10)
    start = time.perf_counter()
    anchor = select_anchor(x[:, :, 10:-1].double() @ w[:, None], h, seeds)
    slots = Slots(x[:, :, 10:], h, w, anchor.selected)
    alt = select_anchor(
        x[:, :, 10:-1].double().roll(16, 1) @ w[:, None], h.roll(16, 1), seeds
    )
    setup = time.perf_counter() - start
    draw = stream(seeds, size, steps * 5, 741000 + seeds[0])
    methods = ["H1", "CheckCPA", "ExtraH1"] + BASE + DUAL + CHECK + OTHER
    if case == "pilot":
        methods = PILOT
    elif case == "cal":
        methods = [args.pick]
    elif case == "buffered":
        methods = ["CheckCPA", "CheckResCPA", "CheckResH1", "All", "CheckH1"]
    elif case != "scarce":
        methods = [
            "H1",
            "CPA",
            "CheckH1",
            args.pick,
            "CheckResH1",
            "All",
            "CheckShuffle",
            "SV",
        ]
    methods = list(dict.fromkeys(methods))
    write_json(
        path / "receipt.json",
        dict(
            device=device,
            seeds=seeds,
            case=case,
            part=part,
            bank=bank,
            start=first,
            pick=args.pick,
            methods=methods,
            eps=args.eps,
            setup=setup,
            rank=slots.rank.tolist(),
            swap_rank=alt.mask.sum(1).tolist(),
            mask=anchor.mask.tolist(),
            corr=anchor.correlation.tolist(),
            cutoff=anchor.cutoff.tolist(),
            condition=torch.linalg.cond(w.mT @ slots.n @ w).tolist(),
        ),
    )
    print(case, "rank", np.bincount(slots.rank.cpu().numpy()), flush=True)
    times = {}
    for name in methods:
        slow = name == "Slow"
        m = EnsembleWorldModel(ds, seeds, k, init, gate=0.1 if slow else None).cuda()
        m.load_state_dict(state, strict=not slow)
        opt = torch.optim.Adam(
            [p for key, p in m.named_parameters() if key != "gate"], lr=0.003
        )
        opt.load_state_dict(copy.deepcopy(adam))
        opt.param_groups[0]["lr"] = 0.003
        if slow:
            opt.add_param_group(dict(params=[m.gate], lr=0.003))
        assert (
            state_model_hash({k: v for k, v in m.state_dict().items() if k != "gate"})
            == first
        )
        axes = {
            "All": anchor.all_scores,
            "Random": anchor.random,
            "Fixed2": anchor.all_scores[:, :, :2],
        }.get(name, anchor.selected)
        budget = 0.03 if name.startswith("Dual") and "Tight" not in name else args.eps
        guard = CrossFit(gx, w @ axes, budget)
        curves = []
        overhead = []

        @torch.no_grad()
        def log(i, model):
            torch.cuda.synchronize()
            tic = time.perf_counter()
            ww = model.encoder.mT
            val = readout(ww, ds, "validation" if donor else part)
            curves.append(
                dict(
                    step=i,
                    arm=val[:, 0].tolist(),
                    obj=val[:, 1].tolist(),
                    train=guard.errors(ww).amax(1).tolist(),
                    **{k: v.tolist() for k, v in slots.diagnostics(ww).items()}
                )
            )
            overhead.append(time.perf_counter() - tic)

        torch.cuda.reset_peak_memory_stats()
        length = steps
        if name == "ExtraH1":
            length = int(
                np.clip(
                    round(steps * (times[args.pick] + setup) / times["H1"]),
                    steps,
                    steps * 5,
                )
            )
        torch.cuda.synchronize()
        tic = time.perf_counter()
        info = {}
        if name.startswith("Exact"):
            exactfit(m, opt, name, x, a, draw, steps, slots, log, grid)
        elif name in ["H1", "ExtraH1", "SV", "Slow", "MH", "CPA", "Shuffle"]:
            fit(
                m,
                opt,
                "H1" if name == "ExtraH1" else name,
                x,
                a,
                draw,
                length,
                log=log,
                grid=grid if length == steps else (0, length),
            )
        else:
            info = train(m, opt, name, x, a, draw, steps, guard, slots, log, grid)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tic - sum(overhead)
        times[name] = elapsed
        peak = torch.cuda.max_memory_allocated() / 2**20
        with torch.no_grad():
            ww = m.encoder.mT
            audit = arrays(ds, part, "observations")
            held = guard.folds[0](ww, audit)[1].tolist()
            common = (
                CrossFit(gx, slots.target, args.eps).folds[0](ww, audit)[1].tolist()
            )
            metrics = measure(m, ds, part, "cuda")
            strat = stratify(m, ds, part)
            for j, r in enumerate(metrics):
                r.update(
                    strat[j],
                    held=held[j],
                    selected=common[j],
                    train=curves[-1]["train"][j],
                    **{k: v[j] for k, v in info.items()}
                )
        np.savez_compressed(
            path / (name + ".npz"),
            **{k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}
        )
        write_json(
            path / (name + ".json"),
            dict(
                method=name,
                budget=budget,
                start=first,
                seconds=elapsed,
                steps=length,
                peak_mib=peak,
                curves=curves,
                metrics=metrics,
            ),
        )
        print(
            case,
            name,
            np.round(
                [
                    np.mean([r[k] for r in metrics])
                    for k in ("arm", "obj", "pred5", "geometry", "train", "held")
                ],
                5,
            ),
            "bad",
            np.sum(np.array(held) > 0.03),
            "reject",
            max(info.get("reject", [0])),
            round(elapsed, 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "case",
        choices=[
            "pilot",
            "cal",
            "buffered",
            "scarce",
            "joint",
            "easy",
            "background",
            "archive",
            "fresh",
        ],
    )
    p.add_argument("--out", type=Path, default=Path("../raw"))
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--pick", default="CheckCPA")
    p.add_argument("--eps", type=float, default=0.03)
    p.add_argument("--bank", type=Path)
    run(p.parse_args())
