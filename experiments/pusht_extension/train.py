"""Additional arms with independent paths. Run from the repository root."""

from concurrent.futures import ThreadPoolExecutor

import torch
import numpy as np
from experiments.pusht.run import Run, gpu, save_export, source
from experiments.pusht.data import ROOT, Bank, pixels
from experiments.pusht.design import SEEDS, classify, digest, freeze, read
from mh_peira_svreg import MHPEIRALoss

OUT = ROOT.parent / "gate2ax"


def cap(module, args, z):
    return z[..., :4].repeat(*([1] * (z.ndim - 1)), 48)


def reverse(curve):
    return [dict(c, agent=c["block"], block=c["agent"]) for c in curve]


class Extension(Run):
    def __init__(self, bank, seed, mode, arm):
        super().__init__(bank, seed, arm, 0.003 if arm in ("B", "C") else 0.0)
        self.mode = mode
        self.path = OUT / mode / self.path.name
        self.path.mkdir(parents=True, exist_ok=True)
        self.contract.update(mode=mode, freeze=digest(OUT / "design.json"))
        assert self.total == 5017 and self.half == 2508
        if mode == "early":
            assert arm == "C"
            self.peira = MHPEIRALoss(
                192, horizons=(1,), total_steps=self.total - self.half
            ).cuda()
        else:
            assert mode == "stress"
            self.model.projector.register_forward_hook(cap)

    def update(self, *args, **kwargs):
        if self.mode == "early" and self.step >= self.total - self.half:
            ema, self.peira = self.peira, None
            try:
                return super().update(*args, **kwargs)
            finally:
                self.peira = ema
        return super().update(*args, **kwargs)

    def execute(self, parent):
        receipt = gpu()
        torch.cuda.reset_peak_memory_stats()
        freeze(self.path / "contract.json", dict(**self.contract, parent=parent))
        if (self.path / "last.pt").exists():
            self.load(self.path / "last.pt")
        elif parent:
            path = self.path.parent / f"{self.seed}_parent/last.pt"
            if digest(path) != parent:
                raise RuntimeError("parent changed")
            self.load(path, True)
            adam = sorted(set(int(v["step"]) for v in self.opt.state.values()))
            assert adam == [self.half] and (
                self.peira is None or int(self.peira.step) == 0
            )
            freeze(
                self.path / "fork.json",
                dict(sha=parent, adam=adam, step=self.step, ema=0),
            )
        with ThreadPoolExecutor(2) as pool:
            self.loop(pool)
        active = int(self.peira.step) if self.peira else 0
        assert active == (
            2509
            if self.mode == "early" or self.arm == "B"
            else 5017
            if self.arm == "C"
            else 0
        )
        drift = None
        if self.mode == "early":
            drift = save_export(
                self.path,
                self.model,
                self.config,
                self.bank.info,
                pixels(self.bank.probes["train"][1][:8])[:, None],
            )
            assert self.curve[0] == read(ROOT / self.path.name / "curve.json")[0]
        freeze(
            self.path / "complete.json",
            dict(
                gpu=receipt,
                checkpoint=digest(self.path / "last.pt"),
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                seconds=self.elapsed,
                export_drift=drift,
                steps=len(self.logs),
                active=active,
                clipping=float(np.mean([v["norm"] > 1 for v in self.logs])),
                jitter=sum(v.get("jitter_h1", 0) > 0 for v in self.logs),
            ),
        )


def main():
    OUT.mkdir(exist_ok=True)
    gpu()
    assert read(ROOT / "stability.json")["alpha"] == 0.003
    freeze(
        OUT / "design.json",
        dict(
            source=source(),
            extension=digest(__file__),
            protocol=digest("docs/mh_peira/PUSHT_EXTENSION.md"),
            data=digest(ROOT / "data.json"),
            original=digest(ROOT / "finals.json"),
            seeds=SEEDS,
            early_steps=2509,
            stress=4,
            alpha=0.003,
        ),
    )
    bank = Bank()
    parents = {}
    for mode, arms in [("early", ["C"]), ("stress", ["parent", "A", "B", "C"])]:
        finals = {}
        for arm in arms:
            for seed in SEEDS:
                path = OUT / mode / f"{seed}_{arm}"
                parent = parents[str(seed)]["sha"] if arm in ("A", "B") else None
                if not (path / "complete.json").exists():
                    print(mode, seed, arm, flush=True)
                    run = Extension(bank, seed, mode, arm)
                    run.execute(parent)
                    del run
                    torch.cuda.empty_cache()
                done = read(path / "complete.json")
                curve = read(path / "curve.json")
                assert done["checkpoint"] == digest(path / "last.pt")
                assert (
                    read(path / "contract.json")["order"]
                    == read(ROOT / path.name / "contract.json")["order"]
                )
                row = dict(sha=done["checkpoint"], curve=digest(path / "curve.json"))
                if arm == "parent":
                    parents[str(seed)] = dict(
                        **row, status=classify(curve), reversed=classify(reverse(curve))
                    )
                else:
                    assert [c["pct"] for c in curve] == list(range(0, 101, 5))
                    if parent:
                        assert read(path / "fork.json")["sha"] == parent and curve[
                            :11
                        ] == read(path.parent / f"{seed}_parent/curve.json")
                    if mode == "early":
                        row["weights"] = digest(
                            path / "exports/pusht/weights_epoch_1.pt"
                        )
                    finals[path.name] = row
            if arm == "parent":
                freeze(OUT / mode / "parents.json", parents)
        freeze(OUT / mode / "finals.json", finals)
        print(mode, "frozen", flush=True)


if __name__ == "__main__":
    main()
