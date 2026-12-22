"""Paired prevention, recovery and matched ablations."""

from .base import *
from mh_peira_svreg.interaction import Response, alignment, preserve
from experiments.cpa_decision.tasks import distances
import hashlib


def arch_hash(net):
    h = hashlib.sha256()
    for k, w in net.state_dict().items():
        h.update(k.encode())
        h.update(w.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def teacher(s, key):
    net = core.pilot_model(core.pilot_cell(s, 64), 10)[0].cuda()
    net.load_state_dict(
        torch.load(cp(s, key), map_location="cpu", weights_only=False)["model"]
    )
    net.requires_grad_(False).eval()
    return net


def response(raw):
    x = raw["rgb"]
    g = raw["target"][:, None, None, :]
    d = distances(x, g)
    phi = x[..., 4] - g[..., 4]
    q = np.concatenate(
        [
            (x[..., :4] - g[..., :4]) / 100,
            np.sin(phi)[..., None],
            np.cos(phi)[..., None],
            np.exp(-((d[..., :1] / 60) ** 2) - (d[..., 1:2] / 0.65) ** 2),
            raw["labels"][..., :1],
        ],
        -1,
    )
    return q


class Aux:
    def __init__(self, s, arm):
        self.arm = arm
        data = dict(np.load(R / "train.npz"))
        a = data["actions"]
        self.img = np.concatenate([data["x"], data["aim"][:, None]], axis=1)
        commands = np.concatenate(
            [a.reshape(256, 32, -1), a.cumsum(2)[:, :, 4::5].reshape(256, 32, -1)], -1
        )
        y = response(data) if arm not in ("U", "V") else np.load(R / "pixels.npy")

        def normalize(v):
            v = torch.as_tensor(v, dtype=torch.float32, device="cuda")
            dims = tuple(range(v.ndim - 1))
            return (
                (v - v.mean(dims, keepdim=True))
                / v.std(dims, keepdim=True).clamp_min(0.01)
            ).clamp(-5, 5)

        self.y = normalize(y)
        self.a = normalize(commands)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(s + 752000)
            self.net = Response(y.shape[-1]).cuda()
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=0.002, weight_decay=0.001
        )

    def __call__(self, r):
        self.opt.zero_grad(set_to_none=True)
        ids = np.random.default_rng(100000 * r.seed + r.i).choice(
            256, 24, replace=False
        )
        r.model.eval()
        img = pixels(self.img[ids].reshape(-1, 224, 224, 3))[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = r.model.encode({"pixels": img})["emb"]
            if r.adapter is not None:
                z = r.adapter(img, z)
        r.model.train()
        z = z.float().reshape(len(ids), 3, 192)
        if self.arm == "D":
            z = z.detach().requires_grad_()
        pred = self.net(z, self.a[ids])
        y = self.y[ids]
        if self.arm == "W":
            y = torch.stack([y[:, 0], y[:, 1].roll(1, 1)], 1)
        term, m = alignment(
            pred,
            y,
            0 if self.arm in ("F", "Q", "U") else 7,
            shuffle=self.arm == "N",
            absolute=self.arm == "Y",
        )
        # A fixed auxiliary gradient budget at the projected features. The same
        # scalar multiplies the head gradient, which is clipped independently.
        grad = torch.autograd.grad(term, z, retain_graph=True)[0]
        norm = grad.norm().detach()
        scale = (0.01 / norm.clamp_min(1e-10)).clamp_max(30)
        return term * scale, dict(
            **m, scale=scale, feature_grad=norm * scale, aux_loss=term.detach()
        )

    def finish(self):
        torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), 1, error_if_nonfinite=True
        )
        self.opt.step()


def fit(r, k):
    s = r.seed
    parent = "A" if k in ("EC", "EF") else k[1:] if k in ("TEC", "TEF") else "B"
    phase = "competition" if parent == "A" else "rescue"
    arm = k[-1] if k.startswith("E") else "H" if k.startswith("T") else k
    f = cp(s, parent)
    while not (J / f"{s}_{parent}.json").exists():
        time.sleep(4)
    assert digest(f) == read(J / f"{s}_{parent}.json")["sha"]
    r.restore(f)
    assert r.i == (768 if parent == "A" else 1024)
    if arm == "S":
        assert not r.model.predict_residual
        r.slow = True
        r.model.gate = torch.nn.Parameter(torch.full((192,), 0.1, device="cuda"))
        r.opt.add_param_group({"params": [r.model.gate]})
    if arm in ("P", "Q"):
        state = core.rng_state()
        fixed = teacher(s, parent)
        core.restore_rng(state)

        def adapter(img, z):
            with torch.no_grad():
                ref = fixed.encode({"pixels": img})["emb"]
            return preserve(ref, z)

        r.adapter = adapter
    if arm not in ("H", "S"):
        r.extra = Aux(s, arm)
    start = r.i
    t = time.monotonic()
    for j in range(256):
        r.step(phase)
        if r.extra is not None:
            r.extra.finish()
        if (j + 1) % 64 == 0:
            print(s, k, j + 1, round(time.monotonic() - t, 1), r.logs[-1], flush=True)
    secs = time.monotonic() - t
    r.save(cp(s, k))
    if r.extra is not None:
        core.atomic_torch(
            F / f"{s}_{k}_readout.pt",
            dict(weights=r.extra.net.state_dict(), opt=r.extra.opt.state_dict()),
        )
    info = dict(
        seed=s,
        key=k,
        parent=parent,
        arm=arm,
        phase=phase,
        sha=digest(cp(s, k)),
        model=arch_hash(r.model),
        peak=torch.cuda.max_memory_allocated(),
        seconds=secs,
        logs=r.logs[start:],
    )
    write(J / f"{s}_{k}.json", info)
    print("COMPLETE", s, k, secs, flush=True)


def main(s, keys):
    receipt(s, "train_" + keys[0])
    r = Learner(s)
    for k in keys:
        if (J / f"{s}_{k}.json").exists():
            assert digest(cp(s, k)) == read(J / f"{s}_{k}.json")["sha"]
            continue
        r.extra = None
        r.adapter = None
        assert not r.slow
        fit(r, k)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
