"""Continue bank controls after an infeasible full-score initialization.

Reject infeasible replicas before any update. Preserve original minibatch and
SVReg streams even in a smaller valid subset. Never modify a frozen source.
"""

import argparse
import copy
from pathlib import Path
import time
import torch
import numpy as np
from . import run as runner
from .run import (
    restore,
    sample,
    arrays,
    action_history,
    select_anchor,
    CrossFit,
    receipt,
    write_json,
    EnsembleWorldModel,
    Slots,
    stream,
    state_model_hash,
    readout,
    GRID,
    train,
    fit,
    measure,
    stratify,
)
from .design import read


def main(case, bank):
    dev = receipt()
    path = Path("../raw") / case
    r = read(path / "receipt.json")
    seeds, ds, state, adam, sha = restore(
        bank, expected=68 if case == "archive" else 40
    )
    assert (
        r["start"] == state_model_hash(state)
        and sha == r["bank"]
        and seeds == r["seeds"]
    )
    for s, d in zip(seeds, ds):
        d["guards"] = sample(d, s, "joint", 14, 64)
    x, a = [arrays(ds, "train", key) for key in ("observations", "actions")]
    gx = arrays(ds, "guards", "observations")
    w = state["encoder"].to(x).mT.double()
    h = action_history(a, 10)
    anchor = select_anchor(x[:, :, 10:-1].double() @ w[:, None], h, seeds)
    slots = Slots(x[:, :, 10:], h, w, anchor.selected)
    init = CrossFit(gx, w @ anchor.all_scores, 0.015).errors(w)
    eligible = init.amax(1) <= 0.015
    print(
        case,
        "infeasible",
        int((~eligible).sum()),
        "of",
        len(ds),
        "maximum",
        float(init.max()),
        flush=True,
    )
    write_json(
        path / "recovery.json",
        dict(
            device=dev,
            start=r["start"],
            seeds=seeds,
            initial=init.tolist(),
            eligible=eligible.tolist(),
            reason="infeasible full-score teacher at initialization",
        ),
    )
    draw = stream(seeds, 64, 3000, 741000 + seeds[0])
    for name in ["CheckShuffle", "SV", "All"]:
        if (path / (name + ".json")).exists():
            continue
        ix = eligible if name == "All" else torch.ones_like(eligible)
        if not ix.any():
            continue
        ids = [j for j, b in enumerate(ix.tolist()) if b]
        group = [ds[j] for j in ids]
        sub = [seeds[j] for j in ids]
        m = EnsembleWorldModel(group, sub, 4, "biased").cuda()
        m.load_state_dict({k: v[ids] for k, v in state.items()})
        opt = torch.optim.Adam(m.parameters(), lr=0.003)
        history = copy.deepcopy(adam)
        for d in history["state"].values():
            for key, v in d.items():
                if v.ndim:
                    d[key] = v[ids]
        opt.load_state_dict(history)
        opt.param_groups[0]["lr"] = 0.003
        target = w @ anchor.all_scores if name == "All" else slots.target
        guard = CrossFit(gx[ix], target[ix], 0.015)
        plan = (draw[0][:, ix], draw[1][:, ix], draw[2])
        subset = Slots(x[ix][:, :, 10:], h[ix], w[ix], anchor.selected[ix])
        curves = []

        @torch.no_grad()
        def log(i, model):
            ww = model.encoder.mT
            val = readout(ww, group, "validation")
            curves.append(
                dict(
                    step=i,
                    arm=val[:, 0].tolist(),
                    obj=val[:, 1].tolist(),
                    train=guard.errors(ww).amax(1).tolist(),
                    **{k: v.tolist() for k, v in subset.diagnostics(ww).items()}
                )
            )

        torch.cuda.reset_peak_memory_stats()
        tic = time.perf_counter()
        info = {}
        if name == "SV":
            fit(m, opt, "SV", x, a, plan, 600, log=log, grid=GRID)
        else:
            old = runner.SVRegLoss

            class SubsetDirections(old):
                def forward(self, z, *, generator):
                    v = torch.randn(
                        len(ds), 4, 64, device=z.device, generator=generator
                    )
                    return super().forward(
                        z,
                        directions=(v / v.norm(dim=1, keepdim=True).clamp_min(1e-8))[
                            ix
                        ],
                    )

            try:
                if name == "All":
                    runner.SVRegLoss = SubsetDirections
                info = train(
                    m, opt, name, x[ix], a[ix], plan, 600, guard, subset, log, GRID
                )
            finally:
                runner.SVRegLoss = old
        elapsed = time.perf_counter() - tic
        with torch.no_grad():
            audit = arrays(group, "test", "observations")
            held = guard.folds[0](m.encoder.mT, audit)[1].tolist()
            common = (
                CrossFit(gx[ix], slots.target[ix], 0.015)
                .folds[0](m.encoder.mT, audit)[1]
                .tolist()
            )
            metrics = measure(m, group, "test", "cuda")
            strat = stratify(m, group, "test")
            for j, t in enumerate(metrics):
                t.update(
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
                start=r["start"],
                seconds=elapsed,
                steps=600,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                curves=curves,
                metrics=metrics,
                seeds=sub,
            ),
        )
        print(
            case, name, len(group), np.mean([v["joint"] for v in metrics]), flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["archive", "fresh"])
    p.add_argument("bank", type=Path)
    args = p.parse_args()
    main(args.case, args.bank)
