"""Fixed, learned and control targets. Projection acts on the actual parameter step."""

from .rescue import *
from experiments.cpa_decision.tasks import visible


def mat(a):
    return torch.as_tensor(a, device="cuda", dtype=torch.float32)


def encode(m, x):
    return m.encode({"pixels": pixels(x.reshape(-1, 224, 224, 3))[:, None]})["emb"][
        :, 0
    ]


def params(m):
    return [
        p
        for n, p in m.named_parameters()
        if n.startswith(("encoder.layers.11.", "projector."))
    ]


def flat(y, p, keep=False):
    return torch.cat(
        [v.flatten() for v in torch.autograd.grad(y, p, retain_graph=keep)]
    )


@torch.no_grad()
def add(p, d):
    for v, t in zip(p, d.split([v.numel() for v in p])):
        v.add_(t.view_as(v))


def protect(m, x):
    a = encode(m, x)[:, :16].view(4, 8, 2).mean(1).flatten()
    J = torch.stack([flat(q, params(m), True) for q in a])
    # rank-revealing SVD of the small anchor Gram matrix
    w, v = torch.linalg.eigh((J @ J.T).double())
    k = w > w.max() * 1.0e-8
    return (v[:, k].T / w[k, None].sqrt()).float() @ J, a.detach()


def proj(U, g):
    return g - U.T @ (U @ g)


def images(name):
    if name == "design":
        return np.load(D / "design.npy")
    return np.load("runs/compatibility/" + name + ".npz")["x"]


def raw(tag, kind, x):
    if kind == "direct":

        def label(im):
            y = visible(im)
            a = y[4] * np.arange(1, 4)
            return np.r_[y[2:4] / 100, np.sin(a), np.cos(a)]

        v = np.stack([label(b) - label(a) for a, b in x])
        return np.repeat(v[:, None], 2, axis=1)
    t = np.load(O / f"{tag}_banks.npz")["t"].astype("d")
    t = t[:, :, 6:] if kind == "grid" else t[:, :, :6]
    return t.reshape(len(t), 2, -1)


def transform(kind, x, z):
    t = raw("design", kind, x).mean(1)
    _, d, v = np.linalg.svd(t, full_matrices=False)
    assert d[7] > 1e-7
    B = v[:8].T * (np.sqrt(len(t)) / d[:8])
    u, s, v = np.linalg.svd(
        (t @ B).T @ (z[:, 1, 16:] - z[:, 0, 16:]), full_matrices=False
    )
    assert s.min() > 1.0e-7
    Q = np.pad(u @ v, ((0, 0), (16, 0)))
    assert np.max(abs(Q @ Q.T - np.eye(8))) < 1.0e-5
    return (
        B,
        Q,
        dict(
            spectrum=d.tolist(),
            frac=float(sum(d[:8] ** 2) / sum(d**2)),
            alignment=s.tolist(),
        ),
    )


class Correct:
    def __init__(self, s, m, arm):
        self.arm = arm
        self.x = images("fit")
        self.anchor = np.load("runs/visual/frames.npy", mmap_mode="r")[:4, 0].copy()
        a = load(s, "A")
        z = images("design")
        kind = (
            "direct"
            if arm.startswith("direct")
            else ("grid" if arm == "grid" else "cue")
        )
        with torch.no_grad():
            v = probes.features(a, z.reshape(-1, 224, 224, 3))[0].reshape(-1, 2, 192)
            B, Q, rec = transform(kind, z, v)
            if arm == "random":
                Q[:, 16:] = np.linalg.qr(
                    np.random.default_rng(s + 31).normal(size=(176, 8))
                )[0].T
            self.Q = mat(Q)
            self.y = mat(raw("fit", kind, self.x)[:, 0] @ B)
            if arm == "shuffle":
                self.y = self.y[np.random.default_rng(s + 90).permutation(len(self.x))]
            if arm in ("replay", "distill"):
                self.teacher = mat(
                    probes.features(a, self.x.reshape(-1, 224, 224, 3))[0].reshape(
                        -1, 2, 192
                    )
                )
            write(O / f"{s}_{arm}_basis.json", rec)
        self.Q.requires_grad_(arm.endswith("learn"))
        self.s = s

    def step(self, m, j):
        m.eval()
        p = params(m)
        idx = np.random.default_rng(self.s * 10000 + j).choice(len(self.x), 16, False)
        x = self.x[idx]
        U, a = protect(m, self.anchor)
        z = encode(m, x).reshape(-1, 2, 192)
        dz = z[:, 1] - z[:, 0]
        if self.arm == "replay":
            e = z - self.teacher[idx]
        elif self.arm == "distill":
            e = dz - (self.teacher[idx, 1] - self.teacher[idx, 0])
        else:
            e = dz @ self.Q.T - self.y[idx]
        loss = 0.5 * e.square().mean()
        if self.Q.requires_grad:
            q = flat(loss, [self.Q], True).view_as(self.Q)
            with torch.no_grad():
                q[:, :16] = 0
        g = flat(loss, p)
        h = g if self.arm == "unproj" else proj(U, g)
        d = -0.005 * h / h.norm().mul(2.5).clamp(min=1)
        with torch.no_grad():
            old = [v.clone() for v in p]
            add(p, d)
            b = encode(m, self.anchor)[:, :16].view(4, 8, 2).mean(1).flatten()
            err = (b - a).square().mean().sqrt()
            accept = bool(err <= 0.001) or self.arm == "unproj"
            if not accept:
                for u, v in zip(p, old):
                    u.copy_(v)
            elif self.Q.requires_grad:
                self.Q.add_(q, alpha=-0.005)
        return dict(
            i=j,
            loss=loss.item(),
            grad=g.norm().item(),
            projected=h.norm().item(),
            rank=len(U),
            drift=err.item(),
            accepted=accept,
            step=d.norm().item(),
            q=self.Q.norm().item(),
        )
