"""Sensitivity only. Quantize every command to the logger's precision before scoring."""

import json
import numpy as np
import pandas as pd
import torch
from .logged import (
    receipt,
    OLD,
    E,
    FOLDER,
    MODELS,
    collect,
    generate_bank,
    policies,
    value,
)


@torch.no_grad()
def audit():
    device = receipt()
    ft = dict(np.load(OLD / "scarce_11200.npz"))
    threshold = json.loads((E / "threshold.json").read_text())["threshold"]

    def tensor(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.double)

    rows = []
    for i, r in enumerate(ft["radius"]):
        s = 11200 + i
        batch = generate_bank(s, r, ft["full0"][i], 124, 1024)
        batch[2] = batch[2].float().double()
        j, y = batch[-2:]
        for m in MODELS:
            with np.load(FOLDER / (m + ".npz")) as z:
                w = {k: tensor(v[i]) for k, v in z.items()}
            with np.load(E / "calibrators" / f"{s}_{m}.npz") as z:
                raw, pred = collect(w, batch, tensor(z["beta"]))
                act, _ = policies(
                    raw, pred, tensor(z["cuts"]), tensor(z["scale"]), [float(threshold)]
                )
                np.testing.assert_array_equal(j.cpu().numpy(), z["audit_j"])
                ref = z["audit_base"]
                alt = np.where(z["audit_ratio"] > float(threshold), z["audit_alt"], ref)
                mu = pred.mean(-1)
                change = value(mu, j, y, act[threshold]) - value(mu, j, y, act["whole"])
                rows.append(
                    dict(
                        seed=s,
                        model=m,
                        delta=change.mean().item(),
                        base_swaps=int((act["whole"].cpu().numpy() != ref).sum()),
                        policy_swaps=int((act[threshold].cpu().numpy() != alt).sum()),
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(E / "precision.csv", index=False)
    (E / "precision_device.json").write_text(json.dumps(device, indent=2) + "\n")
    print(
        d.groupby("model").agg(dict(delta="mean", base_swaps="sum", policy_swaps="sum"))
    )


if __name__ == "__main__":
    audit()
