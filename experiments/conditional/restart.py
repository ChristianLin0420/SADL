"""Secondary intervention on the archived, validation-selected donor bank."""

from pathlib import Path
import json
import pickle
import copy

import torch
import numpy as np
from experiments.linear_dynamics.run_final_gate import (
    bank_entries,
    verify_bank,
    cohorts,
    select_replicas,
    verify_selected_data,
)
from experiments.linear_dynamics.runner import (
    EnsembleWorldModel,
    _clip_independently,
    write_json,
)
from experiments.linear_dynamics.run_rescue import recovery_time
from experiments.pusht_confirm.device import verify
from experiments.conditional.contact import measure
from mh_peira_svreg import MHPEIRALoss, SVRegLoss
from mh_peira_svreg.residual_projection import action_history
from mh_peira_svreg.residual_peira import ResidualH1


def restore(root, expected=68):
    cfg = json.loads((root / "frozen_protocol.json").read_text())
    donors, entries = [], []
    for group in cohorts(cfg):
        label = "cohort" + str(group[0])
        obj = torch.load(
            root / "donors" / label / "last.pt", map_location="cpu", weights_only=False
        )
        donors.append(obj)
        entries.append(bank_entries(obj, label))
    bank = verify_bank(root, entries)
    seeds, data, parts = [], [], []
    for obj, rows in zip(donors, entries):
        ix = [i for i, r in enumerate(rows) if r["eligible"]]
        if not ix:
            continue
        part = select_replicas(obj, ix)
        datasets = []
        for seed in part["contract"]["seeds"]:
            seeds.append(seed)
            with open(root / "data" / f"seed{seed}.pkl", "rb") as f:
                datasets.append(pickle.load(f))
        verify_selected_data(part, datasets)
        parts.append(part)
        data.extend(datasets)
    assert seeds == bank["eligible_seeds"] and (expected is None or len(seeds) == expected)
    model = {k: torch.cat([p["model"][k] for p in parts]) for k in parts[0]["model"]}
    opt = copy.deepcopy(parts[0]["optimizer"])
    for idx, state in opt["state"].items():
        for key in state:
            values = [p["optimizer"]["state"][idx][key] for p in parts]
            if values[0].ndim:
                state[key] = torch.cat(values)
            else:
                assert all(float(v) == 2000 for v in values)
    return seeds, data, model, opt, bank["bank_sha256"]


def main():
    receipt = verify(0)
    receipt.pop("process_listing")
    torch.use_deterministic_algorithms(True)
    seeds, data, state, adam, bank = restore(Path("runs/mh_final_gate"))
    n = len(seeds)
    observations, actions = [
        torch.tensor(np.stack([d["train"][k] for d in data]), device="cuda")
        for k in ["observations", "actions"]
    ]
    idx = torch.arange(n, device="cuda")[:, None, None]
    sv = SVRegLoss(64)
    for method in ("SV", "H1", "CPA", "HistoryShuffle"):
        m = EnsembleWorldModel(data, seeds, 4, "biased").cuda()
        m.load_state_dict(state)
        opt = torch.optim.Adam(m.parameters())
        opt.load_state_dict(copy.deepcopy(adam))
        opt.param_groups[0]["lr"] = 0.003
        peira = (
            MHPEIRALoss(4, horizons=(1,), replicas=n, total_steps=600)
            if method == "H1"
            else ResidualH1(4, replicas=n, total_steps=600, full_rank=True)
        ).cuda()
        g = torch.Generator(device="cuda").manual_seed(61281)
        r = torch.Generator(device="cuda").manual_seed(61282)
        curves = [[] for s in seeds]
        for t in range(601):
            if t in (0, 25, 50, 100, 200, 400, 600):
                metrics = measure(m, data, "validation", "cuda")
                for c, v in zip(curves, metrics):
                    c.append(dict(step=t, object_r2=v["obj"], arm_r2=v["arm"]))
                print(method, t, sum(v["joint"] for v in metrics), flush=True)
            if t == 600:
                break
            ep = torch.randint(32, (n, 64, 1), device="cuda", generator=g)
            times = torch.randint(
                103, (n, 64, 1), device="cuda", generator=g
            ) + torch.arange(27, device="cuda")
            a = actions[idx, ep, times[..., :-1]]
            z = m.encode(observations[idx, ep, times[..., 10:]])
            loss = (m.predict(z, a[:, :, 10:]) - z[:, :, 1:]).square().mean(
                (1, 2, 3)
            ) + sv(z, generator=r)
            if method == "H1":
                loss = loss + 0.1 * peira(z)["loss"]
            elif method != "SV":
                w = action_history(a, 10)
                loss = (
                    loss
                    + 0.1 * peira(z, w if method == "CPA" else w.roll(1, 1))["loss"]
                )
            assert torch.isfinite(loss).all()
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            _clip_independently(m)
            opt.step()
        scores = measure(m, data, "test", "cuda")
        write_json(
            Path("runs/cpa/restart") / (method + ".json"),
            dict(
                gpu=receipt,
                bank=bank,
                method=method,
                rows=[
                    dict(seed=s, validation=c, step=recovery_time(c), **v)
                    for s, c, v in zip(seeds, curves, scores)
                ],
            ),
        )


if __name__ == "__main__":
    main()
