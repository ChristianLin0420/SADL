"""Use the prior training loop unchanged except for diagnostic auxiliary pairs."""

from unittest.mock import patch
import numpy as np
import torch
from experiments.pusht_replication import train as prior
from experiments.pusht.run import Bank
from .design import (
    OUT,
    SEEDS,
    ARMS,
    KEYS,
    Matched,
    read,
    digest,
    freeze,
    sources,
    select,
    training_state,
)


class Final(prior.Replica):
    def __init__(self, bank, seed, arm, dev=False):
        assert arm in ARMS
        with patch.object(prior, "OUT", OUT):
            super().__init__(bank, seed, arm, dev)
        if arm in "ML":
            self.alpha = 0.003
            self.contract.update(alpha=self.alpha)
            self.peira = Matched(192, horizons=(1,), total_steps=2509).cuda()
            self.peira.lag = 1 if arm == "M" else 2
            self.peira.register_forward_pre_hook(self.capture)

    def update(self, monitor=False, images=None):
        if self.arm not in "ML":
            return super().update(monitor, images)
        ema = self.peira
        if self.step >= 2509:
            self.peira = None
        else:
            start = self.order[self.step * self.batch : (self.step + 1) * self.batch]
            x = self.bank.motion[start[:, None] + np.arange(0, 40, 5)]
            ix, mags = select(x, self.seed, self.step)
            h = ema.lag - 1
            ema.chosen = ix[h]
        try:
            row = super().update(monitor, images)
            if self.peira is not None:
                chosen = mags[h][ema.chosen]
                assert len(chosen) == row["pairs_h1"]
                row.update(
                    n=len(chosen),
                    sum=chosen.sum(0).tolist(),
                    sq=(chosen**2).sum(0).tolist(),
                )
            return row
        finally:
            self.peira = ema

    def execute(self):
        with patch.object(prior, "OUT", OUT):
            super().execute()


def main():
    dev = read(OUT / "development.json")
    assert (
        dev["sources"] == sources()
        and dev["replay"]
        and dev["partition"] == digest(OUT / "partition.json")
    )
    freeze(
        OUT / "freeze.json",
        dict(
            sources=sources(),
            dev=digest(OUT / "development.json"),
            partition=digest(OUT / "partition.json"),
            ridges=digest(OUT / "ridges.json"),
            seeds=SEEDS,
            arms=ARMS,
            steps=5017,
            batch=256,
            active=2509,
            alpha=0.003,
            bootstrap=[24680, 10000],
        ),
    )
    bank = Bank()
    finals = {}
    for arm in ARMS:
        if arm == "M":
            bank.motion = training_state(bank)
        for seed in SEEDS:
            key = f"{seed}_{arm}"
            folder = OUT / key
            if not (folder / "complete.json").exists():
                print("starting", key, flush=True)
                r = Final(bank, seed, arm)
                r.execute()
                del r
                torch.cuda.empty_cache()
            done = read(folder / "complete.json")
            state = torch.load(
                folder / "last.pt", map_location="cpu", weights_only=False
            )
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
            active = 0 if state["peira"] is None else int(state["peira"]["step"])
            assert active == (0 if arm == "A" else 2509)
            assert sum("energy" in v for v in state["logs"]) == active
            finals[key] = dict(
                sha=done["checkpoint"],
                curve=digest(folder / "curve.json"),
                weights=digest(folder / "exports/pusht/weights_epoch_1.pt"),
                active=active,
                order=state["contract"]["order"],
            )
            assert curve[0] == read(OUT / f"{seed}_A/curve.json")[0]
            assert state["contract"]["order"] == finals[f"{seed}_A"]["order"]
            del state
            print("complete", key, flush=True)
    assert set(finals) == set(KEYS)
    freeze(OUT / "finals.json", finals)


if __name__ == "__main__":
    main()
