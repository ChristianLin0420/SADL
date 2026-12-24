"""Single-device matched, resumable PushT study."""

import argparse
import hashlib
import math
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from engine import pilot_predict, pilot_terms
from protocol import learning_rate, pilot_cell
from train_mixed import pilot_model, atomic_json, atomic_torch, restore_rng, rng_state
from mh_peira_svreg import MHPEIRALoss, SVRegLoss
from mh_peira_svreg.gpu_isolation import verify_gpu1
from .data import Bank, ROOT, pixels
from .design import SEEDS, choose, classify, digest, freeze, read
from .plan import evaluate
from .probe import probe


def gpu():
    subprocess.run(
        ["nvidia-smi", "--id=1", "--query-gpu=uuid,memory.free", "--format=csv"],
        check=True,
    )
    return verify_gpu1()


def save_export(path, model, config, info, sample):
    import hydra
    from omegaconf import OmegaConf

    out = path / "exports/pusht"
    out.mkdir(parents=True, exist_ok=True)
    atomic_torch(out / "weights_epoch_1.pt", model.state_dict())
    atomic_json(out / "config.json", config)
    OmegaConf.save(OmegaConf.create(config), out / "config.yaml")
    atomic_json(
        out / "action_stats.json", dict(mean=info["mean"], std=info["std"], ddof=1)
    )
    copy = hydra.utils.instantiate(config)
    copy.load_state_dict(
        torch.load(out / "weights_epoch_1.pt", map_location="cpu", weights_only=True)
    )
    with torch.no_grad():
        ref = model.eval().encode({"pixels": sample})["emb"]
        export = copy.cuda().eval().encode({"pixels": sample})["emb"]
        torch.testing.assert_close(export, ref, rtol=1e-5, atol=1e-5)
        return float((export - ref).abs().max())


class Run:
    def __init__(self, bank, seed, arm, alpha, batch=256, checkpoint=False):
        torch.use_deterministic_algorithms(True)
        self.bank, self.seed, self.arm, self.alpha = bank, seed, arm, alpha
        self.c = pilot_cell(seed, batch)
        self.c.update(deterministic=True, workers=2, prefetch_factor=1)
        self.c["checkpoint_encoder"] = checkpoint
        self.batch = batch
        self.total = math.ceil(len(bank.starts) / batch)
        self.half = self.total // 2
        self.order = np.random.default_rng(seed).permutation(bank.starts)
        self.end = self.half if arm == "parent" else self.total
        self.path = ROOT / f"{seed}_{arm}"
        self.path.mkdir(exist_ok=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.model, self.config = pilot_model(self.c, bank.actions.size(1) * 5)
        self.model.cuda()
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.c["lr"], weight_decay=0.001
        )
        self.sv = SVRegLoss(64)
        self.peira = None
        if arm in ("B", "C", "dev"):
            n = self.total - self.half if arm == "B" else self.total
            self.peira = MHPEIRALoss(192, horizons=(1,), total_steps=n).cuda()
        self.step = 0
        self.curve, self.logs = [], []
        self.elapsed = 0.0
        self.contract = dict(
            seed=seed,
            arm=arm,
            alpha=alpha,
            c=self.c,
            total=self.total,
            data=digest(ROOT / "data.json"),
            order=hashlib.sha256(self.order.tobytes()).hexdigest(),
        )

    def save(self, name="last.pt"):
        atomic_torch(
            self.path / name,
            dict(
                model=self.model.state_dict(),
                opt=self.opt.state_dict(),
                peira=None if self.peira is None else self.peira.state_dict(),
                rng=rng_state(),
                step=self.step,
                curve=self.curve,
                logs=self.logs,
                elapsed=self.elapsed,
                contract=self.contract,
            ),
        )

    def load(self, path, parent=False):
        state = torch.load(path, map_location="cpu", weights_only=False)
        contract = self.contract.copy()
        if parent:
            contract.update(arm="parent", alpha=0.0)
            if (
                self.arm not in ("A", "B")
                or state["step"] != self.half
                or state["peira"] is not None
            ):
                raise ValueError("invalid fork point")
        if contract != state["contract"]:
            raise ValueError("incompatible run")
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        if self.peira is not None and not parent:
            self.peira.load_state_dict(state["peira"])
        self.step, self.curve = state["step"], state["curve"]
        if not parent:
            self.elapsed, self.logs = state["elapsed"], state["logs"]
        restore_rng(state["rng"])

    def update(self, monitor=False, images=None):
        i = self.step
        lr = learning_rate(self.c, i, self.total)
        for group in self.opt.param_groups:
            group["lr"] = lr
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        indices = self.order[i * self.batch : (i + 1) * self.batch]
        x, a = self.bank.batch(indices, images)
        with torch.autocast("cuda", torch.bfloat16):
            z = self.model.encode({"pixels": x})["emb"]
            y = pilot_predict(self.model, z, a)
        base, aux, values = pilot_terms(
            z, y, self.sv, self.peira, self.seed * 1000000 + i
        )
        if monitor and self.peira is not None:
            gb, ga = [
                torch.autograd.grad(v, z, retain_graph=True)[0].float().norm()
                for v in (base, aux)
            ]
            values.update(
                raw_ratio=ga / gb,
                condition=torch.linalg.cond(
                    self.peira.noise[0] + 0.1 * torch.eye(192, device="cuda")
                ),
            )
        loss = base + self.alpha * aux if self.alpha else base
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 1.0, error_if_nonfinite=True
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(i)
        self.opt.step()
        self.step += 1
        if self.peira is not None:
            expected = self.step - (
                self.half if self.arm == "B" else getattr(self, "ema_origin", 0)
            )
            if self.peira.step.item() != expected:
                raise RuntimeError("EMA schedule advanced incorrectly")
        row = dict(
            step=self.step,
            lr=lr,
            loss=float(loss.detach()),
            norm=float(norm),
            **{k: float(v) for k, v in values.items()},
        )
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError(row)
        self.logs.append(row)
        return row

    def study(self, parent_hash=None):
        receipt = gpu()
        torch.cuda.reset_peak_memory_stats()
        freeze(self.path / "contract.json", dict(**self.contract, parent=parent_hash))
        if (self.path / "last.pt").exists():
            self.load(self.path / "last.pt")
        elif parent_hash:
            path = ROOT / f"{self.seed}_parent/last.pt"
            if digest(path) != parent_hash:
                raise ValueError("changed parent")
            self.load(path, True)
            atomic_json(
                self.path / "fork.json",
                dict(
                    sha=parent_hash,
                    step=self.step,
                    adam=sorted(set(int(v["step"]) for v in self.opt.state.values())),
                    ema=0 if self.peira is None else int(self.peira.step),
                ),
            )
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.loop(pool)
        drift = save_export(
            self.path,
            self.model,
            self.config,
            self.bank.info,
            pixels(self.bank.probes["train"][1][:8])[:, None],
        )
        atomic_json(
            self.path / "complete.json",
            dict(
                gpu=receipt,
                checkpoint=digest(self.path / "last.pt"),
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                seconds=self.elapsed,
                export_drift=drift,
                steps=len(self.logs),
                clipping=np.mean([v["norm"] > 1 for v in self.logs]),
                jitter=sum(v.get("jitter_h1", 0) > 0 for v in self.logs),
            ),
        )

    def loop(self, pool):
        grid = {self.total * i // 20: i * 5 for i in range(21)}
        pending = {}
        t = time.monotonic()
        while True:
            if self.step in grid and (
                not self.curve or self.curve[-1]["step"] != self.step
            ):
                st = rng_state()
                row = dict(
                    step=self.step, pct=grid[self.step], **probe(self.model, self.bank)
                )
                restore_rng(st)
                self.curve.append(row)
                atomic_json(self.path / "curve.json", self.curve)
                self.elapsed += time.monotonic() - t
                self.save()
                print(
                    self.seed,
                    self.arm,
                    self.step,
                    self.end,
                    row["block"],
                    row["agent"],
                    self.elapsed,
                    flush=True,
                )
                t = time.monotonic()
            if self.step == self.end:
                break
            for i in range(self.step, min(self.end, self.step + 3)):
                if i not in pending:
                    pending[i] = pool.submit(
                        self.bank.images,
                        self.order[i * self.batch : (i + 1) * self.batch],
                    )
            self.update(self.step % 50 == 0, pending.pop(self.step).result())


def develop(batch, checkpoint):
    receipt = gpu()
    bank = Bank(dev=True)
    r = Run(bank, 9001, "dev", 0.0, batch, checkpoint)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(64):
        r.update()
    ratios = [r.update(True)["raw_ratio"] for _ in range(32)]
    atomic_json(ROOT / "gradients.json", r.logs)
    alpha, medians = choose(ratios)
    print("calibration", medians, alpha, flush=True)
    r.alpha = alpha
    # Both paths inherit the exact same state. Clear the treatment EMA at intervention.
    cold = MHPEIRALoss(192, horizons=(1,), total_steps=100).cuda()
    r.peira = cold
    start = r.step
    r.ema_origin = start
    r.save("paired.pt")
    timings = {}
    for name in ("base", "h1"):
        r.alpha = 0.0 if name == "base" else alpha
        r.peira = None if name == "base" else cold
        r.load(r.path / "paired.pt")
        t = time.monotonic()
        for _ in range(100):
            r.update(True)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - t
        logs = r.logs[-100:]
        atomic_json(ROOT / f"{name}_100.json", logs)
        timings[name] = dict(
            seconds=elapsed,
            clip=float(np.mean([v["norm"] > 1.0 for v in logs])),
            jitter=sum(v.get("jitter_h1", 0) > 0 for v in logs),
        )
        print(name, timings[name], flush=True)
    r.save("resume.pt")
    one = r.update(True)
    expected = {k: v.detach().cpu().clone() for k, v in r.model.state_dict().items()}
    r.load(r.path / "resume.pt")
    two = r.update(True)
    np.testing.assert_array_equal(list(one.values()), list(two.values()))
    for k, v in r.model.state_dict().items():
        torch.testing.assert_close(v.cpu(), expected[k], rtol=0, atol=0)
    r.load(r.path / "resume.pt")
    drift = save_export(
        r.path, r.model, r.config, bank.info, bank.batch(r.order[:1])[0]
    )
    atomic_json(
        ROOT / "stability.json",
        dict(
            gpu=receipt,
            alpha=alpha,
            medians=medians,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            total=r.total,
            drift=drift,
            batch=batch,
            checkpoint=checkpoint,
            timings=timings,
            restart_delta=abs(one["loss"] - two["loss"]),
        ),
    )
    print("smoke CEM", evaluate(r.path, True), flush=True)


def source():
    paths = [
        "train.py",
        "evaluate.py",
        "eval/protocol.py",
        "src/engine.py",
        "src/train_mixed.py",
        "src/protocol.py",
        "docs/mh_peira/GATE2A.md",
    ]
    paths.extend(str(p) for p in sorted(Path("experiments/pusht").glob("*.py")))
    paths.extend(str(p) for p in sorted(Path("src/mh_peira_svreg").glob("*.py")))
    return {p: digest(p) for p in paths}


def study():
    dev = read(ROOT / "stability.json")
    smoke = evaluate(ROOT / "9001_dev", True)
    alpha, medians = choose(
        [r["raw_ratio"] for r in read(ROOT / "gradients.json")[-32:]]
    )
    if alpha != dev["alpha"] or dev["drift"] > 1e-5 or medians != dev["medians"]:
        raise ValueError("development results changed")
    freeze(
        ROOT / "freeze.json",
        dict(
            dev=dev,
            smoke=smoke,
            source=source(),
            code=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            manifest=digest(ROOT / "data.json"),
            seeds=SEEDS,
            arms=["A", "B", "C"],
            projections=64,
            ridge=0.1,
            horizons=[1],
            threshold=0.7,
        ),
    )
    bank = Bank()
    parents = {}
    finals = {}
    for arm in ("parent", "A", "B", "C"):
        for seed in SEEDS:
            path = ROOT / f"{seed}_{arm}"
            parent_hash = parents[str(seed)]["sha"] if arm in ("A", "B") else None
            if not (path / "complete.json").exists():
                r = Run(
                    bank,
                    seed,
                    arm,
                    alpha if arm in ("B", "C") else 0.0,
                    dev["batch"],
                    dev["checkpoint"],
                )
                r.study(parent_hash)
                del r
                torch.cuda.empty_cache()
            complete = read(path / "complete.json")
            curve = read(path / "curve.json")
            if (
                complete["checkpoint"] != digest(path / "last.pt")
                or complete["export_drift"] > 1e-5
            ):
                raise RuntimeError("checkpoint integrity")
            if arm == "parent":
                parents[str(seed)] = dict(
                    sha=complete["checkpoint"],
                    status=classify(curve),
                    curve=digest(path / "curve.json"),
                )
            else:
                if [c["pct"] for c in curve] != list(range(0, 101, 5)):
                    raise ValueError("incomplete curve")
                if parent_hash:
                    fork = read(path / "fork.json")
                    if fork != dict(
                        sha=parent_hash,
                        step=dev["total"] // 2,
                        adam=[dev["total"] // 2],
                        ema=0,
                    ):
                        raise RuntimeError("fork mismatch")
                    if curve[:11] != read(ROOT / f"{seed}_parent/curve.json"):
                        raise RuntimeError("bad matched parent")
                finals[path.name] = dict(
                    sha=complete["checkpoint"],
                    curve=digest(path / "curve.json"),
                    weights=digest(path / "exports/pusht/weights_epoch_1.pt"),
                )
        if arm == "parent":
            freeze(ROOT / "parents.json", parents)
    freeze(ROOT / "finals.json", finals)
    print("all endpoints frozen", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["develop", "study", "report"])
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.batch, args.checkpoint)
    elif args.stage == "study":
        study()
    else:
        from .report import report

        report()


if __name__ == "__main__":
    main()
