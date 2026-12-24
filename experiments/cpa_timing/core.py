"""Single-rank matched optimizer. Warm starts and branches include Adam and RNG state."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time, math, json, random, hashlib, copy
import numpy as np
import torch
from experiments.cpa_pusht.data import receipt, extract, sha
from experiments.cpa_pusht.train import masks
from experiments.pusht.data import Bank
from protocol import pilot_cell
from train_mixed import pilot_model, atomic_json, atomic_torch, rng_state, restore_rng
from engine import pilot_predict, pilot_terms
from mh_peira_svreg import SVRegLoss
from mh_peira_svreg.direction import MatrixH1

D = Path("docs/mh_peira/conditional/timing")
R = Path("runs/timing")
OLD = Path("runs/visual")
PAIR = {
    "A": "BB",
    "HC": "HH",
    "HE": "HB",
    "HL": "BH",
    "CE": "CH",
    "CL": "HC",
    "SE": "SH",
    "SL": "HS",
    "CS": "XH",
}
SEEDS = range(7400, 7410)


def read(f):
    return json.loads(f.read_text())


def lr(i):
    if i < 50:
        return 0.00025 * (i + 1) / 50
    if i < 4352:
        return 0.00025
    return 0.000125 * (1 + math.cos(math.pi * (i + 1 - 4352) / 665))


def init(stage):
    R.mkdir(exist_ok=True, parents=True)
    D.mkdir(exist_ok=True, parents=True)
    gpu = receipt()
    atomic_json(D / (stage + "_gpu.json"), gpu)
    print(stage, gpu, flush=True)
    return Bank(dev=True)


def zero():
    return np.zeros((4, 4))


class Runner:
    def __init__(self, b, s):
        self.b, self.seed = b, s
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        self.order = np.random.default_rng(s).permutation(b.starts)
        assert math.ceil(len(self.order) / 256) == 5017
        self.model = pilot_model(pilot_cell(s, 256), 10)[0].cuda()
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=0.00025, weight_decay=0.001
        )
        self.floor = SVRegLoss(64)
        self.i = 0
        self.logs = []
        self.curve = []
        self.weights = {"H": zero()}
        self.branch("B")

    def branch(self, k):
        self.k = k
        self.aux = self.ref = None
        if k != "B":
            self.aux = MatrixH1(
                192, torch.tensor(self.weights[k][None], dtype=torch.float32), 2048
            ).cuda()
            if k != "H":
                self.ref = MatrixH1(192, torch.zeros(1, 4, 4), 2048).cuda()

    def save(self, f):
        atomic_torch(
            f,
            dict(
                model=self.model.state_dict(),
                opt=self.opt.state_dict(),
                i=self.i,
                seed=self.seed,
                logs=self.logs,
                curve=self.curve,
                rng=rng_state(),
                k=self.k,
                weights=self.weights,
                aux=None if self.aux is None else self.aux.state_dict(),
                ref=None if self.ref is None else self.ref.state_dict(),
            ),
        )

    def restore(self, f):
        r = torch.load(f, map_location="cpu", weights_only=False)
        assert r["seed"] == self.seed
        self.model.load_state_dict(r["model"])
        self.opt.load_state_dict(r["opt"])
        self.i, self.logs, self.curve, self.weights = (
            r["i"],
            r["logs"],
            r["curve"],
            r["weights"],
        )
        self.branch(r["k"])
        for k in ("aux", "ref"):
            if r[k] is not None:
                getattr(self, k).load_state_dict(r[k])
        restore_rng(r["rng"])

    def calibrate(self):
        state = rng_state()
        z = extract(self.model, np.load(OLD / "frames.npy", mmap_mode="r")[:512])
        u = np.load(OLD / "data.npz")["cmd"][:512].mean(2)
        m = masks(z, u)
        self.weights.update(C=m["CPA"][0], S=m["spectral"][0], X=m["CPA"][0])
        audit = {k: {**a, "M": w.tolist()} for k, (w, a) in m.items()}
        audit["order"] = hashlib.sha256(self.order.tobytes()).hexdigest()
        atomic_json(D / f"{self.seed}_mask.json", audit)
        restore_rng(state)
        print(
            "calibrated",
            self.seed,
            audit["CPA"]["trace"],
            audit["CPA"]["weak"],
            flush=True,
        )

    def batch(self, i):
        return self.order[i * 256 : (i + 1) * 256]

    def update(self, images=None, monitor=False):
        i = self.i
        self.model.train()
        for group in self.opt.param_groups:
            group["lr"] = lr(i)
        self.opt.zero_grad(set_to_none=True)
        img, act = self.b.batch(self.batch(i), images)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.model.encode({"pixels": img})["emb"]
            pred = pilot_predict(self.model, z, act)
        z = z.float()
        base, _, vals = pilot_terms(z, pred, self.floor, None, self.seed * 1000000 + i)
        total = base
        metric = {}
        cmp = None
        if self.aux is not None:
            u = act[:, :7].reshape(len(act), 7, 5, 2).mean(2)
            h = torch.cat([u[:, :-2], u[:, 1:-1]], -1)[None]
            if self.k == "X":
                h = h.roll(1, 1)
            aux = self.aux(z[None, :, 2:], h).sum()
            total = base + 0.003 * aux
            metric["aux"] = aux.detach()
            if self.ref is not None:
                ref = self.ref(z[None, :, 2:], h).sum()
                delta = torch.autograd.grad(0.003 * (aux - ref), z, retain_graph=True)[
                    0
                ]
                metric["dz"] = delta.norm()
                metric["ref"] = ref.detach()
                params = [p for p in self.model.parameters() if p.requires_grad]
                cmp = torch.autograd.grad(
                    base + 0.003 * ref, params, retain_graph=True, allow_unused=True
                )
            if monitor:
                metric["condition"] = torch.linalg.cond(
                    self.aux.noise[0, 0].double()
                    + 0.1 * torch.eye(192, device=z.device, dtype=torch.double)
                )
                metric["gb"] = torch.autograd.grad(base, z, retain_graph=True)[0].norm()
                metric["ga"] = torch.autograd.grad(0.003 * aux, z, retain_graph=True)[
                    0
                ].norm()
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 1.0, error_if_nonfinite=True
        )
        if cmp is not None:
            norm0 = torch.stack([g.norm() for g in cmp if g is not None]).norm()
            scale = (1 / (norm0 + 1e-6)).clamp(max=1)
            diffs = []
            for p, g in zip(params, cmp):
                if g is None and p.grad is None:
                    continue
                diffs.append(
                    (
                        (p.grad if p.grad is not None else 0)
                        - (scale * g if g is not None else 0)
                    ).norm()
                )
            metric["clip_delta"] = torch.stack(diffs).norm()
            metric["h1_norm"] = norm0
        self.opt.step()
        self.i += 1
        row = {
            k: float(v.detach())
            for k, v in dict(loss=total, norm=norm, **vals, **metric).items()
        }
        row.update(step=self.i, lr=lr(i))
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError(row)
        self.logs.append(row)
        return row

    def run(self, end, hook=None):
        t = time.monotonic()
        with ThreadPoolExecutor(2) as pool:

            def load(i):
                return pool.submit(self.b.images, self.batch(i))

            if self.i >= end:
                return
            future = load(self.i)
            while self.i < end:
                x = future.result()
                if self.i + 1 < end:
                    future = load(self.i + 1)
                row = self.update(x, self.i % 64 == 0)
                del x
                if self.i % 128 == 0 or self.i == end or self.i == 1:
                    print(
                        self.seed,
                        self.k,
                        self.i,
                        round(row["loss"], 5),
                        round(time.monotonic() - t, 1),
                        flush=True,
                    )
                if hook:
                    hook(self)
