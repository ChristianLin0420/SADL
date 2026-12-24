"""Excluded seed, exact restart and prediction integrity before launch."""

import numpy as np
import torch
from experiments.pusht_replication.develop import initial
from experiments.pusht_replication.train import sha
from .train import Local, OUT, Bank, sources, digest, freeze
from .diagnose import gpu


def main():
    receipt = gpu()
    bank = Bank(dev=True)
    seed = 4098
    pred, logs = {}, {}
    for arm in "WD":
        r = Local(bank, seed, arm, dev=True)
        pred[arm] = initial(r)
        x, a = bank.batch(r.order[:4])
        start = r.order[0]
        np.testing.assert_allclose(
            a[0, :7].cpu().numpy().reshape(35, 2) * bank.info["std"]
            + bank.info["mean"],
            bank.file["action"][start : start + 35],
            atol=1e-4,
        )
        del x, a
        logs[arm] = r.update(True)
        assert logs[arm]["weighted_grad"] > 0
        r.save("resume.pt")
        first = r.update(True)
        expected = {k: sha(v) for k, v in r.model.state_dict().items()}
        ema = {k: sha(v) for k, v in r.peira.state_dict().items()}
        r.load(r.path / "resume.pt")
        assert first == r.update(True)
        assert expected == {k: sha(v) for k, v in r.model.state_dict().items()}
        assert ema == {k: sha(v) for k, v in r.peira.state_dict().items()}
        r.step = 2509 if arm == "W" else 3512
        before = r.peira.step.item()
        after = r.update(True)
        assert (
            r.peira.step.item() == before
            and "energy" not in after
            and after["alpha"] == 0
        )
        del r
        torch.cuda.empty_cache()
    assert len(set(pred.values())) == 1
    for key in ("pred", "svreg", "base_grad"):
        assert logs["W"][key] == logs["D"][key]
    assert logs["W"]["energy"] != logs["D"]["energy"]
    freeze(
        OUT / "development.json",
        dict(
            gpu=receipt,
            resume=True,
            predictions_equal=True,
            alignment=True,
            dev=seed,
            partition=digest(OUT / "partition.json"),
            sources=sources(),
            predictions=pred,
            logs=logs,
        ),
    )
    print(pred, logs)


if __name__ == "__main__":
    main()
