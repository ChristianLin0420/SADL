"""Paired from-scratch Cube runs. The late treatment shares A through K."""

import hashlib
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import hydra
import numpy as np
import torch
from engine import pilot_predict, pilot_terms
from protocol import pilot_cell, learning_rate
from train_mixed import atomic_json, atomic_torch, pilot_model, rng_state, restore_rng
from experiments.pusht.design import freeze, digest, read
from experiments.pusht.data import pixels
from experiments.pusht_confirm.device import verify
from experiments.pusht_confirm.locked import rng_hash
from mh_peira_svreg import MHPEIRALoss, SVRegLoss
from .model import slowness
from .frames import Images, ROOT, DEST
from .data import PCTS, SEEDS, ARMS


def owner(s):
    return int(s % 2)


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def hashmodel(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        if k != "gate":
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def active(arm, i, k):
    return (arm == "E" and i < k) or (arm == "L" and i >= k)


class Bank:
    def __init__(self):
        self.info = read(ROOT / "data.json")
        assert self.info["modified"] == DEST.stat().st_mtime_ns
        self.frames = Images()
        a = np.load(ROOT / "actions.npy")
        self.actions = torch.as_tensor(
            ((np.nan_to_num(a) - self.info["mean"]) / self.info["std"]).astype("f"),
            device="cuda",
        )
        self.starts = np.load(ROOT / "starts.npy")
        self.total = self.info["steps"]
        assert self.total == len(self.starts) // 512 * 2

    def images(self, idx):
        return self.frames(idx[:, None] + np.arange(0, 40, 5))

    def batch(self, idx, rgb):
        a = self.actions[torch.as_tensor(idx[:, None] + np.arange(40), device="cuda")]
        return pixels(rgb).view(len(idx), 8, 3, 224, 224), a.view(len(idx), 8, -1)


class Training:
    def __init__(self, bank, seed, arm, dev=False):
        self.bank, self.seed, self.arm = bank, seed, arm
        self.d = ROOT / f"{seed}_{arm}"
        self.d.mkdir(exist_ok=True)
        self.total = bank.total if not dev else 8
        self.k = self.total // 2
        self.i = 0
        self.order = (
            np.random.default_rng(seed)
            .permutation(bank.starts)[: self.total * 256]
            .reshape(-1, 256)
        )
        c = self.c = pilot_cell(seed, 256)
        c.update(tasks=["cube"], deterministic=True, workers=2, prefetch_factor=1)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        m, conf = pilot_model(c, bank.actions.shape[1] * 5)
        assert not m.predict_residual
        if arm == "S":
            conf["_target_"] = "experiments.cube.model.SlowJEPA"
            m = hydra.utils.instantiate(conf)
            m.intent_actor.requires_grad_(False)
        self.model, self.conf = m.cuda(), conf
        self.opt = torch.optim.AdamW(m.parameters(), lr=c["lr"], weight_decay=0.001)
        self.sv = SVRegLoss(64)
        self.peira = (
            MHPEIRALoss(192, horizons=(1,), total_steps=self.k).cuda()
            if arm in "EL"
            else None
        )
        self.logs = []
        self.snap = {}
        init = ROOT / f"init_{seed}.pt"
        if not init.exists():
            assert arm == "A"
            atomic_torch(
                init,
                dict(model=m.state_dict(), opt=self.opt.state_dict(), rng=rng_state()),
            )
        src = load(init)
        missing, extra = m.load_state_dict(src["model"], strict=False)
        assert missing == (["gate"] if arm == "S" else []) and not extra
        if arm != "S":
            self.opt.load_state_dict(src["opt"])
        assert not self.opt.state
        restore_rng(src["rng"])
        self.init = dict(
            weights=hashmodel(m),
            rng=rng_hash(rng_state()),
            order=hashlib.sha256(self.order.tobytes()).hexdigest(),
            file=digest(init),
        )
        freeze(self.d / "initial.json", self.init)
        assert read(ROOT / f"{seed}_A/initial.json") == self.init
        self.contract = dict(
            seed=seed,
            arm=arm,
            c=c,
            config=conf,
            total=self.total,
            initial=self.init,
            manifest=digest(ROOT / "freeze.json") if not dev else "smoke",
        )
        freeze(self.d / "contract.json", self.contract)
        self.elapsed = 0.0

    def save(self, name):
        atomic_torch(
            self.d / name,
            dict(
                model=self.model.state_dict(),
                opt=self.opt.state_dict(),
                rng=rng_state(),
                step=self.i,
                logs=self.logs,
                snap=self.snap,
                elapsed=self.elapsed,
                contract=self.contract,
                ema=self.peira.state_dict() if self.peira else None,
            ),
        )

    def restore(self, path, fork=False):
        state = load(path)
        expected = self.contract.copy()
        if fork:
            assert self.arm == "L" and state["step"] == self.k and state["ema"] is None
            expected["arm"] = "A"
        assert state["contract"] == expected
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.i = state["step"]
        if self.peira and not fork:
            self.peira.load_state_dict(state["ema"])
        if not fork:
            self.elapsed = state["elapsed"]
            self.logs, self.snap = state["logs"], state["snap"]
        restore_rng(state["rng"])
        if fork:
            assert int(self.peira.step) == 0 and rng_hash(rng_state()) == rng_hash(
                state["rng"]
            )
            assert {int(v["step"]) for v in self.opt.state.values()} == {self.k}
            freeze(
                self.d / "fork.json",
                dict(
                    parent=digest(path),
                    rng=rng_hash(rng_state()),
                    model=hashmodel(self.model),
                    step=self.i,
                ),
            )

    def step(self, rgb):
        i = self.i
        lr = learning_rate(self.c, i, self.total)
        for group in self.opt.param_groups:
            group["lr"] = lr
        x, a = self.bank.batch(self.order[i], rgb)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            z = self.model.encode({"pixels": x})["emb"]
            y = pilot_predict(self.model, z, a)
            if self.arm == "S":
                y = z[:, :-1] + self.model.gate * y
        use = active(self.arm, i, self.k)
        base, aux, stats = pilot_terms(
            z, y, self.sv, self.peira if use else None, self.seed * 1000000 + i
        )
        loss = base
        if self.arm == "S":
            slow = slowness(z)
            loss = loss + slow
            stats.update(slow=slow.detach(), gate=self.model.gate.detach().mean())
        if use:
            loss = base + 0.003 * aux
            if i % 50 == 0 or i == self.k:
                b, u = [
                    torch.autograd.grad(v, z, retain_graph=True)[0].float().norm()
                    for v in (base, aux)
                ]
                stats.update(base_grad=b, aux_grad=u)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 1.0, error_if_nonfinite=True
        )
        self.opt.step()
        self.i += 1
        if self.peira:
            assert int(self.peira.step) == (
                min(self.i, self.k) if self.arm == "E" else self.i - self.k
            )
        row = dict(
            step=self.i,
            lr=lr,
            norm=float(norm),
            loss=float(loss.detach()),
            active=use,
            **{k: float(v) for k, v in stats.items()},
        )
        assert np.isfinite(list(row.values())).all()
        self.logs.append(row)
        return row

    def snapshot(self, pct):
        p = self.d / f"p{pct}.pt"
        atomic_torch(p, self.model.state_dict())
        self.snap[str(pct)] = dict(step=self.i, sha=digest(p))
        if self.i == self.k and self.arm == "A":
            self.save("parent.pt")
        self.save("last.pt")
        print(
            time.ctime(), self.d.name, pct, self.i, round(self.elapsed, 1), flush=True
        )

    def execute(self):
        if (self.d / "last.pt").exists():
            self.restore(self.d / "last.pt")
        elif self.arm == "L":
            self.restore(ROOT / f"{self.seed}_A/parent.pt", True)
        else:
            self.snapshot(0)
        grid = {round(p * self.total / 100): p for p in PCTS}
        if self.i < self.total:
            with ThreadPoolExecutor(1) as pool:
                fetch = pool.submit(self.bank.images, self.order[self.i])
                tick = time.monotonic()
                while self.i < self.total:
                    rgb = fetch.result()
                    if self.i + 1 < self.total:
                        fetch = pool.submit(self.bank.images, self.order[self.i + 1])
                    row = self.step(rgb)
                    if self.i in (1, self.k + 1):
                        if (
                            self.arm == "E"
                            and self.i == 1
                            or self.arm == "L"
                            and self.i == self.k + 1
                        ):
                            baseline = read(ROOT / f"{self.seed}_A/logs.json")[
                                self.i - 1
                            ]
                            assert all(
                                row[k] == baseline[k] for k in ("pred", "svreg")
                            ), (row, baseline)
                    if self.i in grid:
                        self.elapsed += time.monotonic() - tick
                        self.snapshot(grid[self.i])
                        tick = time.monotonic()
        assert len(self.logs) == (self.k if self.arm == "L" else self.total)
        assert sum(r["active"] for r in self.logs) == (
            self.k if self.arm in "EL" else 0
        )
        atomic_json(self.d / "logs.json", self.logs)
        audit_export(self)
        freeze(
            self.d / "complete.json",
            dict(
                receipt=verify(owner(self.seed)),
                seconds=self.elapsed,
                peak=torch.cuda.max_memory_allocated() / 2**20,
                snap=self.snap,
                last=digest(self.d / "last.pt"),
                logs=digest(self.d / "logs.json"),
                contract=digest(self.d / "contract.json"),
            ),
        )


@torch.no_grad()
def audit_export(t):
    m = hydra.utils.instantiate(t.conf)
    m.load_state_dict(load(t.d / "p100.pt"))
    m.cuda().eval()
    t.model.eval()
    x, a = t.bank.batch(t.order[0, :2], t.bank.images(t.order[0, :2]))

    def forward(model):
        z = model.encode({"pixels": x})["emb"]
        return z, model.predict(z[:, :3], model.action_encoder(a[:, :3]))

    z, p = forward(t.model)
    v, r = forward(m)
    torch.testing.assert_close(z, v, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p, r, atol=1e-5, rtol=1e-5)
    y = pilot_predict(t.model, z, a)
    if t.arm == "S":
        y = z[:, :-1] + t.model.gate * y
    torch.testing.assert_close(y[:, :3], r, atol=1e-4, rtol=1e-4)


def main():
    device = int(sys.argv[1])
    print(verify(device), flush=True)
    torch.use_deterministic_algorithms(True)
    cfg = read(ROOT / "freeze.json")
    for path, sha in cfg["files"].items():
        assert digest(path) == sha, path
    b = Bank()
    for seed in SEEDS:
        if owner(seed) != device:
            continue
        for arm in ARMS:
            d = ROOT / f"{seed}_{arm}"
            if (d / "complete.json").exists():
                assert digest(d / "last.pt") == read(d / "complete.json")["last"]
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t = Training(b, seed, arm)
            t.execute()
            del t


if __name__ == "__main__":
    main()
