"""Deterministic visual optimizer and common pre-intervention states."""

import os, sys, time, random
from .cache import J, R, F, read, write, digest, np
from experiments.cpa_dynamic.common import UUID, verify, DEVICE, core, probes, torch
from experiments.pusht.data import pixels
from experiments.cpa_timing.core import pilot_predict, pilot_terms
from experiments.cube.model import slowness

seeds = range(7520, 7524)


def cp(s, k):
    return F / f"{s}_{k}.pt"


def receipt(s, k):
    assert s in seeds
    t = verify(DEVICE)
    assert t["cuda_uuid"] == UUID[DEVICE]
    t.pop("process_listing", None)
    t.update(torch=str(torch.__version__), python=sys.version)
    print(s, k, t, flush=True)
    write(J / f"{s}_{k}_device.json", t)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    core.D = J
    probes.D = J / f"probe{s}"
    probes.R = R


class Learner(core.Runner):
    def __init__(self, s):
        super().__init__(core.Bank(dev=True), s)
        self.clips = np.load(F / "clips.npy", mmap_mode="r")
        self.data = dict(np.load(R / "training.npz"))
        self.cues = torch.tensor(self.data["cues"], device="cuda", dtype=torch.float32)
        self.starts = torch.tensor(self.data["starts"], device="cuda")
        self.rates = torch.arange(40, device="cuda")
        self.extra = None
        self.adapter = None
        self.slow = False

    def step(self, phase):
        i = self.i
        self.model.train()
        for group in self.opt.param_groups:
            group["lr"] = core.lr(i)
        self.opt.zero_grad(set_to_none=True)
        ids = np.random.default_rng(self.seed * 100000 + i).choice(
            self.data["comp" if phase == "competition" else "normal"], 64, replace=False
        )
        img = pixels(self.clips[ids].reshape(-1, 224, 224, 3)).reshape(
            64, 8, 3, 224, 224
        )
        a = self.b.actions[self.starts[ids, None] + self.rates].reshape(64, 8, 10)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.model.encode({"pixels": img})["emb"]
            if self.adapter is not None:
                z = self.adapter(img, z)
            pred = pilot_predict(self.model, z, a)
            if self.slow:
                pred = z[:, :-1] + self.model.gate * pred
        z = z.float()
        loss, _, stats = pilot_terms(z, pred, self.floor, None, self.seed * 1000000 + i)
        if self.slow:
            v = slowness(z)
            loss = loss + v
            stats["slow"] = v
        elif self.aux is not None:
            u = a[:, :7].reshape(len(a), 7, 5, 2).mean(2)
            h = torch.cat([u[:, :-2], u[:, 1:-1]], -1)[None]
            aux = self.aux(z[None, :, 2:], h).sum()
            loss = loss + 0.003 * aux
            stats["h1"] = aux
        if phase != "rescue":
            v = self.cues[ids]
            p = (v[:, :, :2] - 256) / 100
            q = (v[:, :, 2:4] - 256) / 70
            angle = torch.stack([v[:, :, 4].sin(), v[:, :, 4].cos()], -1) * 1.414

            def cue(x, y):
                return (x - y.repeat(1, 1, x.size(2) // 2)).square().mean()

            reg = cue(z[:, :, :16], p)
            if phase == "acquire":
                reg = (
                    reg * 0.25
                    + 0.25 * cue(z[:, :, 16:32], q)
                    + cue(z[:, :, 32:64], angle)
                )
            stats["cue"] = reg
            loss = loss + reg
        if self.extra is not None:
            term, m = self.extra(self)
            stats.update(m)
            loss = loss + term
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 1.0, error_if_nonfinite=True
        )
        self.opt.step()
        self.i += 1
        row = {
            k: float(x.detach()) for k, x in dict(loss=loss, norm=norm, **stats).items()
        }
        assert np.isfinite(list(row.values())).all()
        self.logs.append(row)

    def train_to(self, end, phase, key):
        t = time.monotonic()
        while self.i < end:
            if self.i == 64:
                self.branch("H")
            self.step(phase)
            if self.i % 64 == 0:
                print(
                    self.seed,
                    key,
                    self.i,
                    round(time.monotonic() - t, 1),
                    self.logs[-1],
                    flush=True,
                )
        return time.monotonic() - t


def main(s):
    receipt(s, "prefix")
    r = Learner(s)
    for key, end, phase in [("A", 768, "acquire"), ("B", 1024, "competition")]:
        f = cp(s, key)
        if f.exists():
            r.restore(f)
            assert r.i == end
            continue
        sec = r.train_to(end, phase, key)
        r.save(f)
        write(
            J / f"{s}_{key}.json",
            dict(
                sha=digest(f),
                steps=end,
                phase=phase,
                seconds=sec,
                peak=torch.cuda.max_memory_allocated(),
                logs=r.logs[-(768 if key == "A" else 256) :],
            ),
        )
    print("prefix complete", s)


if __name__ == "__main__":
    main(int(sys.argv[1]))
