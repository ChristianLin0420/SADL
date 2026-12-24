"""Excluded seed. Verify exact fork, EMA continuation, and probe controls."""

import numpy as np
import torch
from experiments.pusht.design import freeze
from experiments.pusht_confirm.device import verify
from experiments.pusht_confirm.locked import hashes
from .train import Training, Bank, audit_export, ROOT
from .rules import readout, timing


def main():
    gpu = verify(1)
    torch.use_deterministic_algorithms(True)
    b = Bank()
    out = {}
    for arm in "AELS":
        t = Training(b, 4299, arm, True)
        if arm == "L":
            t.restore(ROOT / "4299_A/parent.pt", True)
        while t.i < t.total:
            rgb = b.images(t.order[t.i])
            if t.i == (5 if arm == "L" else 1):
                t.save("smoke.pt")
                row = t.step(rgb)
                sig = hashes(t.model)
                t.restore(t.d / "smoke.pt")
                assert row == t.step(rgb) and hashes(t.model) == sig
            else:
                row = t.step(rgb)
            if t.i == 4 and arm == "A":
                t.save("parent.pt")
        t.snapshot(100)
        audit_export(t)
        assert all(r["aux_grad"] > 0 for r in t.logs if "aux_grad" in r)
        out[arm] = t.logs
        print(arm, t.logs[0], flush=True)
        del t
    for k in ("pred", "svreg"):
        assert out["A"][0][k] == out["E"][0][k]
        assert out["A"][4][k] == out["L"][0][k]
    assert out["S"][0]["svreg"] == out["A"][0]["svreg"]
    f, v = [dict(np.load(ROOT / (k + ".npz"))) for k in ("fit", "val")]
    x, z = [np.c_[r["y"], r["contact"]] for r in (f, v)]
    ref = readout(x, z, f, v)[0]
    perm = np.random.default_rng(4299).permutation(len(x) // 64)
    negative = readout(x.reshape(-1, 64, 7)[perm].reshape(-1, 7), z, f, v)[0]
    mixed = readout(x[np.random.default_rng(4299).permutation(len(x))], z, f, v)[0]
    residual = timing(x.reshape(-1, 64, 7)[perm].reshape(-1, 7), z, f, v)
    print(ref, negative, mixed, residual, flush=True)
    assert (
        ref["height"] > 0.99
        and ref["contact"] > 0.99
        and mixed["height"] < 0.1
        and residual["residual"] < 0.1
        and negative["free"] < 0.1
    )
    freeze(
        ROOT / "development.json",
        dict(
            gpu=gpu,
            logs=out,
            positive=ref,
            shuffled=negative,
            independent=mixed,
            residual=residual,
        ),
    )


if __name__ == "__main__":
    main()
