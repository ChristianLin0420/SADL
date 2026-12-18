"""Paired continuations. Every method within a batch sees identical samples per seed."""

import argparse
import copy
import time
import numpy as np
import torch
from experiments.response.run import (
    Model,
    arrays,
    readout,
    measure,
    stream,
    fit,
    action_history,
    select_anchor,
    CrossFit,
    CheckedAdam,
    choose,
    receipt,
    write_json,
    state_model_hash,
    MHPEIRALoss,
    ResidualH1,
    SVRegLoss,
    _clip_independently,
)
from mh_peira_svreg.shared_target import decoder, level, use_loss
from experiments.use.env import sample, SETTINGS
from experiments.use.train import repeat, centered
from .screen import E as ROOT
from .frozen import draw
from mh_peira_svreg.action_cost import initialize, cost_loss
import json


def groups(phase, level_weight, b):
    if phase in ("tight", "loose", "clock"):
        return [[("HS", level_weight, 0)], [("CS", level_weight, 0)]]
    rows = [[("H1", 0, 0)]]
    for t in "HC":
        names = (
            ["10", "S"] if phase == "stress" else ["00", "10", "11", "D", "S", "Stop"]
        )
        if phase == "dev" and t == "C":
            names.extend(["Hist", "Shift"])
        rows.append(
            [
                (t + j, 0 if j == "00" else level_weight, b if j == "11" else 0)
                for j in names
            ]
        )
    return rows


def run(args):
    assert json.loads((ROOT / "screen.json").read_text())["passed"]
    assert args.first == 11200 and args.phase in (
        "dev",
        "stress",
        "clock",
        "tight",
        "loose",
    )
    assert (ROOT / "frozen.json").exists()
    dev = receipt()
    first, case, phase = args.first, args.case, args.phase
    ft = dict(np.load(ROOT / f"{case}_{first}.npz"))
    n = len(ft["active"])
    seeds = list(range(first, first + n))
    bank_digest = None
    folder = ROOT / "models" / f"{case}_{first}_{phase}"
    folder.mkdir(parents=True, exist_ok=True)
    k, _, _, _, init = SETTINGS[case]
    part = "test" if first >= 11400 else "validation"
    ds = [
        {
            key: sample(s, case, r, o, t)
            for key, o, t in [
                ("train", 0, 32),
                ("guards", 4, 64),
                ("probe_fit", 2, 12),
                (part, 3 if part == "test" else 1, 12),
                ("more", 83, 320),
                ("delta", 99, 64),
            ]
        }
        for s, r in zip(seeds, ft["radius"])
    ]
    goal_pool = arrays(ds, "delta", "observations")[:, :, 0]
    goal_pool = goal_pool[:, :32] - goal_pool[:, 32:]
    x, a = [arrays(ds, "train", key) for key in ["observations", "actions"]]
    base = Model(ds, seeds, k, init).cuda()
    opt = torch.optim.Adam(base.parameters(), lr=0.003)
    prefix = []

    def log(i, m):
        with torch.no_grad():
            prefix.append([i, readout(m.encoder.mT, ds, part).tolist()])

    if phase in ("dev", "stress", "clock", "tight", "loose"):
        fit(
            base,
            opt,
            "H1",
            x,
            a,
            stream(seeds, 24, 150, 712000 + first),
            150,
            log=log,
            grid=(0, 50, 100, 150),
        )
    state, adam = copy.deepcopy(base.state_dict()), copy.deepcopy(opt.state_dict())
    initial = state_model_hash(state)
    W = state["encoder"].mT.double()
    anchor = select_anchor(
        x[:, :, 10:-1].double() @ W[:, None], action_history(a, 10), seeds
    )
    teacher = W @ anchor.selected
    gx = arrays(ds, "guards", "observations")
    x, a = [
        torch.cat([v, arrays(ds, "more", key)], 1)
        for v, key in zip([x, a], ["observations", "actions"])
    ]
    steps = args.steps
    max_steps = 900 if phase == "clock" else steps
    gen = torch.Generator(device="cuda").manual_seed(741000 + first)
    rows = torch.randint(x.size(1), (steps, n, 24, 1), device="cuda", generator=gen)
    start = torch.randint(103, rows.shape, device="cuda", generator=gen)
    if max_steps > steps:
        more = torch.randint(
            x.size(1), (max_steps - steps, n, 24, 1), device="cuda", generator=gen
        )
        rows = torch.cat([rows, more])
        start = torch.cat(
            [start, torch.randint(103, more.shape, device="cuda", generator=gen)]
        )
    ix = torch.arange(n, device="cuda")[:, None, None]
    t = torch.arange(27, device="cuda")
    write_json(
        folder / "receipt.json",
        dict(
            device=dev,
            bank=bank_digest,
            seeds=seeds,
            case=case,
            phase=phase,
            prefix=prefix,
            initial=initial,
            args=vars(args),
            active=ft["active"].tolist(),
            groups=groups(phase, args.level, args.use),
        ),
    )
    np.savez_compressed(
        folder / "prefix.npz", **{k: v.cpu().numpy() for k, v in state.items()}
    )
    data = {
        key: torch.as_tensor(v, device="cuda", dtype=torch.double)
        for key, v in ft.items()
    }
    for group in groups(phase, args.level, args.use):
        names = [v[0] for v in group]
        q = len(names)
        checked = names[0] not in ("H1", "Light03")
        cpa = names[0] in ("KeepC", "Light03", "Hist") or names[0].startswith("C")
        head = names[0] not in ("H1", "KeepH", "KeepC", "Light03")
        m = copy.deepcopy(base)
        for key, p in m.named_parameters():
            p.data = repeat(state[key], q)
        optimizer = torch.optim.Adam(m.parameters(), lr=0.003)
        optimizer.load_state_dict(copy.deepcopy(adam))
        for p in m.parameters():
            for key in ("exp_avg", "exp_avg_sq"):
                optimizer.state[p][key] = repeat(optimizer.state[p][key], q)
        if head:
            m.interaction()
            optimizer.param_groups[0]["params"].append(m.cross)
            optimizer.state[m.cross] = dict(
                step=optimizer.state[m.encoder]["step"].clone(),
                exp_avg=torch.zeros_like(m.cross),
                exp_avg_sq=torch.zeros_like(m.cross),
            )
        if head:
            m.cost = torch.nn.Parameter(
                repeat(initialize(n, k, 810000 + first, "cuda"), q)
            )
            optimizer.param_groups[0]["params"].append(m.cost)
            optimizer.state[m.cost] = dict(
                step=optimizer.state[m.encoder]["step"].clone(),
                exp_avg=torch.zeros_like(m.cost),
                exp_avg_sq=torch.zeros_like(m.cost),
            )
        guard = CrossFit(
            repeat(gx, q),
            torch.cat(
                [W @ anchor.all_scores if name == "All" else teacher for name in names]
            ),
            {"tight": 0.0075, "loose": 0.025}.get(phase, 0.015),
        )
        solver = CheckedAdam(m, optimizer, guard) if checked else None
        aux = (
            ResidualH1(k, replicas=n * q, full_rank=True, total_steps=steps)
            if cpa
            else MHPEIRALoss(k, replicas=n * q, horizons=(1,), total_steps=steps)
        ).cuda()
        sv = SVRegLoss(64)
        g = torch.Generator(device="cuda").manual_seed(741001 + first)
        h = torch.Generator(device="cuda").manual_seed(751002 + first)
        d = {key: repeat(v, q) for key, v in data.items()}
        for fold in ("0", "1"):
            d["target" + fold] = torch.cat(
                [
                    (
                        data[
                            {"Single": "single", "CShift": "shifted"}.get(name, "full")
                            + fold
                        ]
                        if name != "Generic"
                        else data["U"][:, :, -2:]
                    )
                    for name in names
                ]
            )

        def coeff(arr):
            return torch.as_tensor(arr, device="cuda").repeat_interleave(n)

        L = coeff([v[1] for v in group]) * d["active"]
        B = coeff([v[2] for v in group]) * d["active"]
        alpha = coeff(
            [{"Light03": 0.03, "Light06": 0.06}.get(name, 0.1) for name in names]
        )
        histmask = coeff([name == "CHist" for name in names]).bool()
        oldmask = coeff([name == "Old" for name in names])
        is_cost = coeff(
            [a[1:] in ("S", "D", "Stop", "Hist", "Shift") for a in names]
        ).float()
        stop = coeff([a.endswith("Stop") for a in names]).bool()[:, None, None]
        structure = coeff([a[1:] != "D" for a in names]).bool()[:, None, None]
        dg = torch.Generator(device="cuda").manual_seed(811000 + first)
        curves = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tic = time.perf_counter()
        for i in range(max_steps):
            j = start[i] + t
            action = repeat(a[ix, rows[i], j[..., :-1]], q)
            obs = repeat(x[ix, rows[i], j[..., 10:]], q)
            z = m.encode(obs)
            act = action[..., 10:, :]
            dirs = repeat(torch.randn(n, k, 64, generator=g, device="cuda"), q)
            loss = (m.predict(z, act) - z[:, :, 1:]).square().mean((1, 2, 3)) + sv(
                z, directions=dirs
            )
            saved = (aux.sigma.clone(), aux.noise.clone())
            if cpa:
                hist = action_history(action, 10)
                out = aux(z, choose(histmask, hist.roll(1, 1), hist))
            else:
                out = aux(z)
            loss = loss + alpha * out["loss"]
            if head:
                w = m.encoder.mT.double()
                U = d["target" + str(i % 2)]
                D = decoder(w.detach(), d["cov" + str(i % 2)], U)
                val = level(w, D, U, d["cov" + str(1 - i % 2)])
                loss = loss + L * val
                if any(v[2] for v in group):
                    loss = loss + B * centered(m, z, obs, act, D, U, d, h, n, q)
                diff = draw(repeat(goal_pool, q), U.float(), dg) if q == 1 else None
                if q > 1:
                    # Common independent observation differences and lengths. Apply the appropriate filter per row.
                    idx = torch.randint(
                        goal_pool.size(1), (n, 288), generator=dg, device="cuda"
                    )
                    raw = goal_pool[torch.arange(n, device="cuda")[:, None], idx]
                    from mh_peira_svreg.action_cost import offsets

                    diff = offsets(
                        repeat(raw, q),
                        U.float(),
                        repeat(
                            0.25
                            + 0.5 * torch.rand(n, 288, 1, generator=dg, device="cuda"),
                            q,
                        ),
                    )
                cost = cost_loss(m, z, obs, act, U.float(), diff, structure, stop)
                loss = loss + is_cost * d["active"] * cost
            if not torch.isfinite(loss).all():
                raise ValueError((names, i))
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            _clip_independently(m)
            if checked:
                ok = solver.step()
                for buf, oldbuf in zip((aux.sigma, aux.noise), saved):
                    buf[0].copy_(choose(ok, buf[0], oldbuf[0]))
            else:
                optimizer.step()
            if i + 1 in (50, 150, 300, steps):
                with torch.no_grad():
                    curves.append(
                        [
                            i + 1,
                            np.concatenate(
                                [readout(v, ds, part) for v in m.encoder.mT.chunk(q)]
                            ).tolist(),
                        ]
                    )
            if phase == "clock" and i % 5 == 4:
                torch.cuda.synchronize()
                if time.perf_counter() - tic >= 15:
                    break
        torch.cuda.synchronize()
        completed = i + 1
        secs = time.perf_counter() - tic
        peak = torch.cuda.max_memory_allocated() / 2**20
        with torch.no_grad():
            held = guard.folds[0](
                m.encoder.mT, repeat(arrays(ds, part, "observations"), q)
            )[1].tolist()
            metrics = measure(m, ds * q, part, "cuda")
        for i, (name, level_weight, b) in enumerate(group):
            sl = slice(n * i, n * (i + 1))
            weights = {
                k: v[sl].detach().cpu().numpy() for k, v in m.state_dict().items()
            }
            if not bool(is_cost[n * i]):
                weights.pop("cost", None)
            np.savez_compressed(folder / (name + ".npz"), **weights)
            items = metrics[sl]
            for ii, r in enumerate(items):
                r.update(
                    held=held[n * i + ii],
                    reject=(
                        float(solver.stats[n * i + ii, 2] / completed)
                        if checked
                        else 0.0
                    ),
                )
            write_json(
                folder / (name + ".json"),
                dict(
                    metrics=items,
                    seconds=secs,
                    batch=q,
                    steps=completed,
                    peak=peak,
                    params=sum(v[0].size for v in weights.values()),
                    level=level_weight,
                    use=b,
                    initial=initial,
                    curves=[[p, v[sl]] for p, v in curves],
                ),
            )
            print(
                name,
                np.round(
                    [
                        np.mean([r[k] for r in items])
                        for k in ("arm", "obj", "held", "reject")
                    ],
                    5,
                ),
                round(secs, 1),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("phase")
    p.add_argument("first", type=int)
    p.add_argument("--level", type=float, default=0.05)
    p.add_argument("--use", type=float, default=1)
    p.add_argument("--steps", type=int, default=450)
    run(p.parse_args())
