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
from mh_peira_svreg.response import reward
from experiments.response.discovery import estimate, blocks
from .env import sample, SETTINGS
from .targets import ROOT


def groups(phase, level_weight, b):
    plain = [("H1", 0, 0)]
    allcells = [
        (t + str(i) + str(j), a, u)
        for t in "HC"
        for i, a in enumerate([0, level_weight])
        for j, u in enumerate([0, b])
    ]
    if phase == "grid":
        return [plain] + [
            [
                (t + str(i) + str(j), a, u)
                for i, a in enumerate([0, 0.05, 0.25])
                for j, u in enumerate([0, 1, 4])
            ]
            for t in "HC"
        ]
    if phase == "stress":
        return [plain, allcells[:4], allcells[4:]]
    if phase == "freeze":
        return [[("Frozen", 0, 0), ("FrozenUse", 0, b)]]
    if phase in ("time", "clock"):
        return [[("H11", level_weight, b)], [("C11", level_weight, b)]]
    if phase == "control":
        return [
            [("KeepH", 0, 0)],
            [("KeepC", 0, 0)],
            [("Light03", 0, 0), ("Light06", 0, 0)],
            [
                ("Hist", level_weight, b),
                ("All", level_weight, b),
                ("Single", level_weight, b),
                ("Generic", level_weight, b),
                ("Shift", level_weight, b),
                ("Old", 0, 0),
            ],
        ]
    return [plain, allcells[:4], allcells[4:]]


def repeat(t, q):
    return t.repeat(q, *([1] * (t.ndim - 1)))


def rollout(m, z, a):
    for j in range(a.shape[2]):
        z = m.predict(torch.stack((z, z), 2), a[:, :, j : j + 1]).squeeze(2)
    return z


def centered(m, z, obs, a, D, U, data, g, n, q):
    # One logged start per window. Each probe stream is independent of the log and the other stream.
    probes = torch.randn(n, 2, a.size(1), 5, 2, device="cuda", generator=g)
    acts = torch.cat([a[:, :, :5], *repeat(probes, q).unbind(1)], dim=1)
    now = z[:, :, 0].detach().repeat(1, 3, 1)
    result = 0.0
    for j in range(5):
        now = rollout(m, now, acts[:, :, j : j + 1])
        if j in (0, 4):
            truth = (
                obs[:, :, j + 1] - obs[:, :, 0] @ data["b" + str(j + 1)].float()
            ) @ U.float()
            result = result + 0.5 * use_loss(*(now @ D.float()).chunk(3, 1), truth)
    return result


def run(args):
    dev = receipt()
    first, case, phase = args.first, args.case, args.phase
    ft = dict(np.load(ROOT / f"{case}_{first}.npz"))
    n = len(ft["active"])
    seeds = list(range(first, first + n))
    bank_digest = None
    if phase == "recovery":
        from .recovery import BANK, restore

        if BANK.exists():
            seeds, bank_ds, restored_state, restored_adam, bank_digest = restore(BANK)
        else:
            from .recovery import portable_restore

            seeds, bank_ds, restored_state, restored_adam, bank_digest = (
                portable_restore()
            )
        assert len(seeds) == n and first == 40 and case == "joint"
        assert np.array_equal(ft["radius"], [v["train"]["radius"] for v in bank_ds])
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
            ]
        }
        for s, r in zip(seeds, ft["radius"])
    ]
    if phase == "recovery":
        for s, d, old, r in zip(seeds, ds, bank_ds, ft["radius"]):
            d["train"] = old["train"]
            d["validation"] = sample(s, case, r, 88, 12)
            d["probe_fit"] = sample(s, case, r, 89, 12)
    x, a = [arrays(ds, "train", key) for key in ["observations", "actions"]]
    base = Model(ds, seeds, k, init).cuda()
    opt = torch.optim.Adam(base.parameters(), lr=0.003)
    prefix = []

    def log(i, m):
        with torch.no_grad():
            prefix.append([i, readout(m.encoder.mT, ds, part).tolist()])

    if phase == "recovery":
        base.load_state_dict(restored_state)
        opt.load_state_dict(restored_adam)
        opt.param_groups[0]["lr"] = 0.003
        log(2000, base)
    else:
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
    if phase == "control":
        old = [estimate(blocks(s, case, r), s) for s, r in zip(seeds, ft["radius"])]
        ft["oc"] = np.stack([u[0] for u in old])
        ft["og"] = np.stack([u[1] for u in old])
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
        guard = CrossFit(
            repeat(gx, q),
            torch.cat(
                [W @ anchor.all_scores if name == "All" else teacher for name in names]
            ),
            0.015,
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
                    data[
                        {"Single": "single", "Shift": "shifted"}.get(name, "full")
                        + fold
                    ]
                    if name != "Generic"
                    else data["U"][:, :, -2:]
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
        histmask = coeff([name == "Hist" for name in names]).bool()
        oldmask = coeff([name == "Old" for name in names])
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
                use = centered(m, z, obs, act, D, U, d, h, n, q)
                loss = loss + L * val + B * use
                if "Old" in names:
                    loss = loss - 0.15 * oldmask * reward(w, d["oc"], d["og"])
            if not torch.isfinite(loss).all():
                raise ValueError((names, i))
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            if phase == "freeze":
                m.encoder.grad.zero_()
            _clip_independently(m)
            if checked:
                if phase == "freeze":
                    for key in ("exp_avg", "exp_avg_sq"):
                        optimizer.state[m.encoder][key].zero_()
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
            if phase == "freeze":
                np.testing.assert_array_equal(
                    weights["encoder"], state["encoder"].cpu().numpy()
                )
            np.savez_compressed(folder / (name + ".npz"), **weights)
            items = metrics[sl]
            for ii, r in enumerate(items):
                r.update(
                    held=held[n * i + ii],
                    reject=float(solver.stats[n * i + ii, 2] / completed)
                    if checked
                    else 0.0,
                )
            write_json(
                folder / (name + ".json"),
                dict(
                    metrics=items,
                    seconds=secs,
                    batch=q,
                    steps=completed,
                    peak=peak,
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
