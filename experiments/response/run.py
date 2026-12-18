"""Shared H1 prefix, checked continuations and independent attribution controls."""

from pathlib import Path
import argparse
import copy
import time
import numpy as np
import torch
from experiments.allocation.run import (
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
    CrossFit,
    CheckedAdam,
    choose,
)
from mh_peira_svreg.response import reward
from .env import SETTINGS, sample, radius_for
from .discovery import blocks, estimate


class Model(EnsembleWorldModel):
    def interaction(self):
        k = self.encoder.size(1)
        self.cross = torch.nn.Parameter(
            self.encoder.new_zeros(len(self.encoder), k * k, 2 * k)
        )

    def predict(self, z, actions):
        base = super().predict(z, actions)
        if not hasattr(self, "cross"):
            return base
        a = z[:, :, :-1]
        phi = (a.unsqueeze(-1) * a.unsqueeze(-2)).flatten(-2).tanh()
        J = (phi @ self.cross[:, None]).unflatten(-1, (2, -1))
        return base + (J * actions.unsqueeze(-1)).sum(-2)


def data(s, case, part):
    r = radius_for(s, case)
    d = {
        key: sample(s, case, r, i, n)
        for key, i, n in [
            ("train", 0, 32),
            ("guards", 4, 64),
            ("probe_fit", 2, 12),
            (part, 1 if part == "validation" else 3, 12),
        ]
    }
    start = time.perf_counter()
    extra = blocks(s, case, r)
    t = time.perf_counter()
    C, G, P, info = estimate(extra, s)
    dt = time.perf_counter() - t
    # Give every continuation access to all response-estimation episodes.
    obs = [
        np.concatenate([b[key] for b in extra.values()])
        for key in ("observations", "actions")
    ]
    return d, obs, C, G, P, info, dt, t - start


def update(m, opt, x, a, draw, steps, guard, method, C, G, weight, log):
    n, k = m.encoder.shape[:2]
    checked = method not in ("H1", "Clock", "Dual", "Light03", "Light06")
    cpa = method not in ("H1", "Clock", "KeepH", "RH", "HeadH")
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
    for i in range(steps + 1):
        if i in {0, 50, 150, steps}:
            log(i, m)
        if i == steps:
            break
        ix = start[i] + t
        act = a[idx, rows[i], ix[..., :-1]]
        z = m.encode(x[idx, rows[i], ix[..., 10:]])
        loss = (m.predict(z, act[..., 10:, :]) - z[:, :, 1:]).square().mean(
            (1, 2, 3)
        ) + sv(z, generator=gen)
        if checked:
            old = (aux.sigma.clone(), aux.noise.clone())
        if cpa:
            h = action_history(act, 10)
            out = aux(z, h.roll(1, 1) if method == "Hist" else h)
        else:
            out = aux(z)
        loss = loss + {"Light03": 0.03, "Light06": 0.06}.get(method, 0.1) * out["loss"]
        if weight:
            loss = loss - weight * reward(m.encoder.mT, C, G)
        if method == "Dual":
            err = guard.errors(m.encoder.mT)
            loss = loss + guard.penalty(err)
        if not torch.isfinite(loss).all():
            raise FloatingPointError((method, i))
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        _clip_independently(m)
        if checked:
            ok = solver.step()
            for buf, before in zip((aux.sigma, aux.noise), old):
                buf[0].copy_(choose(ok, buf[0], before[0]))
        else:
            opt.step()
            if method == "Dual":
                guard.update(err)
    info = {}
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
    return info


def run(args):
    case = args.case
    phase = args.phase
    path = Path("../raw") / phase / case
    path.mkdir(exist_ok=True, parents=True)
    device = receipt()
    first, n = {"pilot": (9100, 16), "cal": (9200, 32), "confirm": (9400, args.n)}[
        phase
    ]
    seeds = list(range(first, first + n))
    part = "test" if phase == "confirm" else "validation"
    k, _, _, _, init = SETTINGS[case]
    ds, obs, cs, gs, ps, infos, secs, sim = zip(*(data(s, case, part) for s in seeds))
    print(case, "ready", n, round(sum(secs), 3), flush=True)
    C, G, P = [
        torch.as_tensor(np.stack(v), device="cuda", dtype=torch.double)
        for v in (cs, gs, ps)
    ]
    x, a = [arrays(ds, "train", key) for key in ("observations", "actions")]
    gx = arrays(ds, "guards", "observations")
    m = Model(ds, seeds, k, init).cuda()
    opt = torch.optim.Adam(m.parameters(), lr=0.003)
    fit(m, opt, "H1", x, a, stream(seeds, 24, 150, 712000 + first), 150)
    state, adam = copy.deepcopy(m.state_dict()), copy.deepcopy(opt.state_dict())
    initial = state_model_hash(state)
    w = state["encoder"].mT.double()
    anchor = select_anchor(
        x[:, :, 10:-1].double() @ w[:, None], action_history(a, 10), seeds
    )
    x, a = [
        torch.cat([buf, torch.as_tensor(np.stack(extra), device="cuda")], 1)
        for buf, extra in zip((x, a), zip(*obs))
    ]
    del obs
    g = torch.Generator(device="cuda").manual_seed(741000 + first)
    rows = torch.randint(x.size(1), (2700, n, 24, 1), generator=g, device="cuda")
    draw = (
        rows,
        torch.randint(103, rows.shape, device="cuda", generator=g),
        741001 + first,
    )
    methods = [
        "H1",
        "RC",
        "KeepH",
        "KeepC",
        "RH",
        "All",
        "Hist",
        "Perm",
        "Dual",
        "HeadH",
        "HeadC",
        "Clock",
        "Light03",
        "Light06",
    ]
    if phase == "pilot":
        methods = [
            "H1",
            "KeepH",
            "KeepC",
            "RH",
            "RC",
            "All",
            "Small",
            "Large",
            "HeadH",
            "HeadC",
            "Hist",
            "Light03",
            "Light06",
        ]
    if phase == "cal":
        methods = [
            "H1",
            "KeepH",
            "KeepC",
            "RH",
            "RC",
            "All",
            "Hist",
            "Perm",
            "HeadH",
            "HeadC",
        ]
    if case != "scarce":
        methods = ["H1", "KeepH", "KeepC", "RH", "RC"]
    write_json(
        path / "receipt.json",
        dict(
            device=device,
            seeds=seeds,
            case=case,
            phase=phase,
            methods=methods,
            eta=args.eta,
            initial=initial,
            rank=anchor.mask.sum(1).tolist(),
            signal=infos,
            estimate_s=sum(secs),
            simulate_s=sum(sim),
            split=part,
        ),
    )
    times = {}
    for method in methods:
        m = Model(ds, seeds, k, init).cuda()
        m.load_state_dict(state)
        assert state_model_hash(m.state_dict()) == initial
        opt = torch.optim.Adam(m.parameters(), lr=0.003)
        opt.load_state_dict(copy.deepcopy(adam))
        if method.startswith("Head"):
            m.interaction()
            opt.param_groups[0]["params"].append(m.cross)
            opt.state[m.cross] = dict(
                step=opt.state[m.encoder]["step"].clone(),
                exp_avg=torch.zeros_like(m.cross),
                exp_avg_sq=torch.zeros_like(m.cross),
            )
        guard = CrossFit(
            gx, w @ (anchor.all_scores if method == "All" else anchor.selected), 0.015
        )
        weight = {"Small": 0.01, "Large": 0.15}.get(
            method,
            args.eta if method in ("RH", "RC", "All", "Hist", "Perm", "Dual") else 0.0,
        )
        curves = []

        @torch.no_grad()
        def log(i, model):
            ww = model.encoder.mT
            val = readout(ww, ds, part)
            curves.append(
                dict(
                    step=i,
                    arm=val[:, 0].tolist(),
                    obj=val[:, 1].tolist(),
                    train=guard.errors(ww).amax(1).tolist(),
                    reward=reward(ww, C, G).tolist(),
                )
            )

        length = 450
        if method == "Clock":
            length = int(
                np.clip(round(450 * (times["RC"] + sum(secs)) / times["H1"]), 450, 2700)
            )
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        tic = time.perf_counter()
        info = update(
            m,
            opt,
            x,
            a,
            draw,
            length,
            guard,
            method,
            C,
            P if method == "Perm" else G,
            weight,
            log,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tic
        times[method] = elapsed
        with torch.no_grad():
            held = guard.folds[0](m.encoder.mT, arrays(ds, part, "observations"))[
                1
            ].tolist()
            metrics = measure(m, ds, part, "cuda")
            for j, r in enumerate(metrics):
                r.update(
                    held=held[j],
                    train=curves[-1]["train"][j],
                    **{key: v[j] for key, v in info.items()}
                )
        np.savez_compressed(
            path / (method + ".npz"),
            **{key: v.detach().cpu().numpy() for key, v in m.state_dict().items()}
        )
        write_json(
            path / (method + ".json"),
            dict(
                method=method,
                start=initial,
                seconds=elapsed,
                steps=length,
                weight=weight,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                curves=curves,
                metrics=metrics,
            ),
        )
        print(
            case,
            method,
            np.round(
                [
                    np.mean([r[k] for r in metrics])
                    for k in ("arm", "obj", "pred5", "geometry", "held")
                ],
                5,
            ),
            "bad",
            np.sum(np.array(held) > 0.03),
            "stall",
            np.sum(np.array(info.get("reject", [0])) >= 0.05),
            round(elapsed, 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["pilot", "cal", "confirm"])
    p.add_argument("case", choices=SETTINGS)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--eta", type=float, default=0.05)
    run(p.parse_args())
