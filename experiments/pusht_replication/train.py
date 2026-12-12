"""Train all matched PushT arms using the audited one-rank Run loop."""

from unittest.mock import patch
import hashlib
import torch
import numpy as np
from experiments.pusht import run
from experiments.pusht.design import classify
from .design import (
    ARMS,
    SEEDS,
    RIDGES,
    ROOT,
    OUT,
    Shuffled,
    MHPEIRALoss,
    permutation,
    freeze,
    read,
    digest,
    sources,
)


def sha(t):
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()


class Replica(run.Run):
    def __init__(self, bank, seed, arm, dev=False):
        with patch.object(run, "ROOT", OUT):
            super().__init__(bank, seed, arm, 0.003 if arm in "BESC" else 0.0)
        self.contract.update(
            data=digest(ROOT / "data.json"),
            replication="dev" if dev else digest(OUT / "freeze.json"),
        )
        if arm in ("E", "S"):
            cls = Shuffled if arm == "S" else MHPEIRALoss
            self.peira = cls(192, horizons=(1,), total_steps=2509).cuda()
        assert (self.total, self.half) == (5017, 2508)
        if self.peira is not None:
            self.peira.register_forward_pre_hook(self.capture)

    def capture(self, module, args):
        if self.norms is not None:

            def record(g):
                self.norms.append(float(g.detach().float().norm()))

            args[0].register_hook(record)

    def update(self, monitor=False, images=None):
        if self.arm in ("E", "S") and self.step >= 2509:
            ema, self.peira = self.peira, None
            try:
                return super().update(monitor, images)
            finally:
                self.peira = ema
        self.norms = [] if monitor and self.peira is not None else None
        if self.arm == "S":
            indices = self.order[self.step * self.batch : (self.step + 1) * self.batch]
            ids = np.searchsorted(self.bank.offset, indices, side="right") - 1
            self.peira.perm = permutation(ids, self.seed, self.step)
        row = super().update(monitor, images)
        if self.norms is not None:
            base, aux = self.norms[:2]
            np.testing.assert_allclose(aux / base, row["raw_ratio"], rtol=1e-4)
            row.update(base_grad=base, aux_grad=aux, weighted_grad=self.alpha * aux)
        return row

    def execute(self, parent=None):
        with patch.object(run, "ROOT", OUT):
            self.study(parent)


def main():
    dev = read(OUT / "development.json")
    assert (
        dev["sources"] == sources()
        and dev["resume"]
        and dev["alignment"]
        and dev["predictions_equal"]
    )
    freeze(
        OUT / "freeze.json",
        dict(
            dev=digest(OUT / "development.json"),
            code=dev["code"],
            sources=sources(),
            partition=digest(OUT / "partition.json"),
            seeds=SEEDS,
            arms=ARMS,
            ridges=RIDGES,
            steps=5017,
            early=2509,
            alpha=0.003,
            bootstrap=[24680, 10000],
            grid=24,
            batch=256,
        ),
    )
    bank = run.Bank()
    parents, finals = {}, {}
    for arm in ("parent", *ARMS):
        for seed in SEEDS:
            key = f"{seed}_{arm}"
            folder = OUT / key
            parent = parents[str(seed)]["sha"] if arm in ("A", "B") else None
            if not (folder / "complete.json").exists():
                print("starting", key, flush=True)
                r = Replica(bank, seed, arm)
                r.execute(parent)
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
            assert state["step"] == (2508 if arm == "parent" else 5017)
            assert (
                done["checkpoint"] == digest(folder / "last.pt")
                and done["export_drift"] <= 1e-5
                and done["gpu"]["physical_gpu"] == 1
            )
            active = 0 if state["peira"] is None else int(state["peira"]["step"])
            assert (
                active
                == {"A": 0, "parent": 0, "B": 2509, "E": 2509, "S": 2509, "C": 5017}[
                    arm
                ]
            )
            row = dict(
                sha=done["checkpoint"],
                curve=digest(folder / "curve.json"),
                weights=digest(folder / "exports/pusht/weights_epoch_1.pt"),
                active=active,
                order=state["contract"]["order"],
            )
            if arm == "parent":
                parents[str(seed)] = dict(**row, status=classify(curve))
            else:
                trace = read(OUT / f"{seed}_parent/curve.json")
                assert (
                    curve[0] == trace[0] and row["order"] == parents[str(seed)]["order"]
                )
                if parent:
                    assert read(folder / "fork.json") == dict(
                        sha=parent, adam=[2508], ema=0, step=2508
                    )
                    assert curve[:11] == trace
                assert [c["pct"] for c in curve] == list(range(0, 101, 5))
                finals[key] = row
            del state
        if arm == "parent":
            freeze(OUT / "parents.json", parents)
        print("completed", arm, flush=True)
    freeze(OUT / "finals.json", finals)
    print("sealed", len(finals), flush=True)


if __name__ == "__main__":
    main()
