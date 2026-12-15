"""Excluded seed and exact continuation checks."""

import torch
from experiments.pusht.run import gpu, Bank
from experiments.pusht_replication.develop import initial
from experiments.pusht_replication.train import sha
from .design import OUT, ARMS, training_state, freeze, digest, sources
from .train import Final


def main():
    receipt = gpu()
    bank = Bank(dev=True)
    bank.motion = training_state(bank)
    seed = 4199
    preds, logs = {}, {}
    for arm in ARMS:
        r = Final(bank, seed, arm, True)
        preds[arm] = initial(r)
        logs[arm] = r.update(True)
        if arm != "A":
            assert logs[arm]["weighted_grad"] > 0
            r.save("resume.pt")
            first = r.update(True)

            def signature(r):
                return [
                    sha(v) for m in (r.model, r.peira) for v in m.state_dict().values()
                ]

            expect = signature(r)
            r.load(r.path / "resume.pt")
            assert first == r.update(True) and expect == signature(r)
            r.step = 2509
            before = r.peira.step.item()
            assert "energy" not in r.update(True) and r.peira.step.item() == before
        del r
        torch.cuda.empty_cache()
    assert len(set(preds.values())) == 1
    for k in ("pred", "svreg"):
        assert len({v[k] for v in logs.values()}) == 1
    assert logs["M"]["n"] == logs["L"]["n"] > 0
    assert logs["M"]["energy"] != logs["L"]["energy"]
    freeze(
        OUT / "development.json",
        dict(
            gpu=receipt,
            replay=True,
            dev=seed,
            partition=digest(OUT / "partition.json"),
            sources=sources(),
            predictions=preds,
            logs=logs,
        ),
    )
    print("verified", preds, logs["M"]["n"])


if __name__ == "__main__":
    main()
