"""Excluded 4299 fork and mechanical tests. Run before production."""

import numpy as np
import torch
from .run import Bank, Training, ROOT, OLD, verify, freeze, read, bind, repack
from .match import arrange, frames_for
from experiments.pusht_confirm.locked import hashes
from mh_peira_svreg.mh_peira import direct_mh_peira_energy, second_moments, MHPEIRALoss


def main():
    gpu = verify(1)
    torch.use_deterministic_algorithms(True)
    b = Bank()
    rows = {}
    rng = np.random.default_rng(29)
    for n in range(1, 40):
        for _ in range(30):
            ep = rng.integers(0, 5, n)
            i, j = arrange(ep * 201 + 9, rng.permutation(10000))
            assert len(i) == min(n, 2 * (n - np.bincount(ep).max()))
    for mode in "LC":
        t = Training(b, 4299, "L", True)
        t.d = ROOT / ("dev_" + mode)
        t.d.mkdir(exist_ok=True)
        t.restore(OLD / "4299_A/parent.pt", True)
        rng = np.random.default_rng(417000 + 4299)
        data = [
            arrange(frames_for(batch), rng.permutation(10000)) for batch in t.order[4:]
        ]
        i, j = data[0]
        z = torch.randn((256, 8, 7), dtype=torch.float64, requires_grad=True)
        x, y = repack(z, i, i), repack(z, i, j)
        torch.testing.assert_close(second_moments(x, 1)[1], second_moments(y, 1)[1])
        assert not torch.allclose(second_moments(x, 1)[0], second_moments(y, 1)[0])
        u = x if mode == "L" else y
        loss = MHPEIRALoss(7, horizons=(1,), total_steps=4).double()(u)["loss"]
        g = torch.autograd.grad(loss, u)[0]
        assert all(g[:, h].norm() > 0 for h in range(2))
        torch.testing.assert_close(
            g,
            torch.autograd.grad(direct_mh_peira_energy(u, horizons=(1,)), u)[0],
            atol=1e-6,
            rtol=1e-6,
        )
        bind(t, mode, data)
        while t.i < t.total:
            im = b.images(t.order[t.i])
            if t.i == 5:
                t.save("smoke.pt")
                row = t.step(im)
                sig = hashes(t.model)
                t.restore(t.d / "smoke.pt")
                assert row == t.step(im) and sig == hashes(t.model)
            else:
                t.step(im)
        rows[mode] = t.logs
        del t
    for key in ["pred", "svreg", "lr"]:
        assert (
            rows["C"][0][key]
            == rows["L"][0][key]
            == read(OLD / "development.json")["logs"]["A"][4][key]
        )
    assert rows["C"][0]["energy"] != rows["L"][0]["energy"]
    freeze(ROOT / "smoke.json", dict(rows=rows, gpu=gpu))
    print("Verified cardinality, gradients, matched marginals, base losses and resume")


if __name__ == "__main__":
    main()
