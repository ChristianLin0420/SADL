"""Train the new arms in a separate directory using the original Run loop."""

from unittest.mock import patch
import torch
import numpy as np
from experiments.pusht_replication import train as prior
from .design import Within, MHPEIRALoss, indices, coefficient, sources
from .diagnose import OUT, OLD, SEEDS, ARMS, KEYS, Bank, read, freeze, digest


class Local(prior.Replica):
    def __init__(self, bank, seed, arm, dev=False):
        assert arm in ("W", "D")
        with patch.object(prior, "OUT", OUT):
            super().__init__(bank, seed, arm, dev)
        self.alpha = 0.003
        self.contract.update(alpha=self.alpha)
        cls = Within if arm == "W" else MHPEIRALoss
        self.peira = cls(192, horizons=(1,), total_steps=2509).cuda()
        self.peira.register_forward_pre_hook(self.capture)

    def update(self, monitor=False, images=None):
        self.alpha = 0.003 * coefficient(self.arm, self.step + 1)
        ema = self.peira
        if not self.alpha:
            self.peira = None
        elif self.arm == "W":
            self.peira.idx = indices(self.batch, self.seed, self.step)
        try:
            row = super().update(monitor, images)
            row["alpha"] = self.alpha
            return row
        finally:
            self.peira = ema

    def execute(self):
        with patch.object(prior, "OUT", OUT):
            super().execute()


def reuse():
    records = read(OLD / "finals.json")
    finals = {}
    for key in KEYS:
        if key[-1] not in "AESC":
            continue
        folder = OUT / key
        folder.mkdir(exist_ok=True)
        for name in [
            "exports",
            "last.pt",
            "curve.json",
            "complete.json",
            "contract.json",
        ]:
            link = folder / name
            if not link.exists():
                link.symlink_to(OLD / key / name)
            assert link.resolve(strict=True) == (OLD / key / name).resolve(strict=True)
        finals[key] = records[key]
    return finals


def main():
    dev = read(OUT / "development.json")
    assert dev["sources"] == sources() and dev["resume"] and dev["predictions_equal"]
    freeze(
        OUT / "freeze.json",
        dict(
            dev=digest(OUT / "development.json"),
            sources=sources(),
            diagnostic=digest(OUT / "diagnostic.json"),
            partition=digest(OUT / "partition.json"),
            ridges=digest(OUT / "ridges.json"),
            seeds=SEEDS,
            arms=ARMS,
            steps=5017,
            batch=256,
            alpha=0.003,
            active=dict(W=2509, D=3512),
            taper=[1506, 3513],
            bootstrap=[24680, 10000],
        ),
    )
    finals = reuse()
    bank = Bank()
    for arm in "WD":
        for seed in SEEDS:
            key = f"{seed}_{arm}"
            folder = OUT / key
            if not (folder / "complete.json").exists():
                print("starting", key, flush=True)
                run = Local(bank, seed, arm)
                run.execute()
                del run
                torch.cuda.empty_cache()
            state = torch.load(
                folder / "last.pt", map_location="cpu", weights_only=False
            )
            done = read(folder / "complete.json")
            curve = read(folder / "curve.json")
            assert state["curve"] == curve and state["contract"][
                "replication"
            ] == digest(OUT / "freeze.json")
            assert (
                state["step"] == done["steps"] == 5017
                and done["gpu"]["physical_gpu"] == 1
                and done["export_drift"] <= 1e-5
            )
            assert done["checkpoint"] == digest(folder / "last.pt")
            assert [r["pct"] for r in curve] == list(range(0, 101, 5))
            assert curve[0] == read(OLD / f"{seed}_A" / "curve.json")[0]
            assert state["contract"]["order"] == finals[f"{seed}_A"]["order"]
            active = int(state["peira"]["step"])
            assert active == (2509 if arm == "W" else 3512)
            np.testing.assert_allclose(
                [r["alpha"] for r in state["logs"]],
                [0.003 * coefficient(arm, t) for t in range(1, 5018)],
                rtol=0,
                atol=0,
            )
            finals[key] = dict(
                sha=done["checkpoint"],
                curve=digest(folder / "curve.json"),
                weights=digest(folder / "exports/pusht/weights_epoch_1.pt"),
                active=active,
                order=state["contract"]["order"],
            )
            del state
            print("complete", key, flush=True)
    assert set(finals) == set(KEYS)
    freeze(OUT / "finals.json", finals)


if __name__ == "__main__":
    main()
