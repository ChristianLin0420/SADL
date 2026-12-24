"""GPU 1 smoke checks before any evaluation seed is trained."""

import subprocess
import numpy as np
import torch
from experiments.pusht import run
from .design import OUT, DEV, sources, freeze, digest
from .train import Replica, sha


@torch.no_grad()
def initial(r):
    x, a = r.bank.batch(r.order[:4])
    r.model.eval()
    z = r.model.encode({"pixels": x})["emb"]
    return sha(run.pilot_predict(r.model, z, a))


def main():
    receipt = run.gpu()
    bank = run.Bank(dev=True)
    assert (
        len(bank.info["replay"]) >= 8
        and np.median([i["next_xy"] for i in bank.info["replay"]]) < 5
    )
    pred, logs = {}, {}
    for arm in ("parent", "E", "C", "S"):
        r = Replica(bank, DEV, arm, dev=True)
        pred[arm] = initial(r)
        x, a = bank.batch(r.order[:4])
        sl = r.order[0]
        raw = bank.file["action"][sl : sl + 35]
        np.testing.assert_allclose(
            a[0, :7].cpu().numpy().reshape(35, 2) * bank.info["std"]
            + bank.info["mean"],
            raw,
            atol=1e-4,
        )
        del x, a
        logs[arm] = r.update(True)
        if arm == "S":
            r.save("resume.pt")
            first = r.update(True)
            expected = {k: sha(v) for k, v in r.model.state_dict().items()}
            before = r.peira.sigma.clone()
            r.load(r.path / "resume.pt")
            assert first == r.update(True)
            assert expected == {k: sha(v) for k, v in r.model.state_dict().items()}
            torch.testing.assert_close(before, r.peira.sigma, atol=0, rtol=0)
            r.step = 2509
            before = r.peira.step.item()
            after = r.update(True)
            assert r.peira.step.item() == before and "energy" not in after
        del r
        torch.cuda.empty_cache()
    assert len(set(pred.values())) == 1
    for key in ("pred", "svreg"):
        assert len({d[key] for d in logs.values()}) == 1
    assert logs["E"]["energy"] != logs["S"]["energy"]
    print(pred, logs, flush=True)
    freeze(
        OUT / "development.json",
        dict(
            gpu=receipt,
            alignment=True,
            predictions_equal=True,
            resume=True,
            dev=DEV,
            source_partition=digest(OUT / "partition.json"),
            code=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            sources=sources(),
            predictions=pred,
            logs=logs,
        ),
    )


if __name__ == "__main__":
    main()
