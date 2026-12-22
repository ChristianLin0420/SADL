"""Differentiable episodic ridge training with disjoint support/query episodes.
A training-only score. Only RGB observations and commands are used.
"""

from .common import *
from experiments.pusht.data import pixels


def center(x):
    return x - x.mean(1, keepdims=True)


def basis(seed):
    return np.linalg.qr(np.random.default_rng(seed + 4387).normal(size=(576, 16)))[0]


def action_features(commands):
    # Absolute feature scaling is fixed. Center inside each action bank.
    chunks = commands.cumsum(axis=2)[:, :, 4::5]
    v = np.concatenate(
        [
            chunks.reshape(*chunks.shape[:2], 10) / 8,
            np.linalg.norm(chunks, axis=-1) / 8,
        ],
        axis=2,
    )
    return center(v)


def representations(z):
    return torch.cat([z[:, 2], z[:, 3] - z[:, 2], z[:, 2] - z[:, 1]], dim=1)


def design(z, a, P):
    r = representations(z)
    q = (r - r.mean(1, keepdim=True)) / (
        r.var(1, unbiased=False, keepdim=True) + 1e-4
    ).sqrt()
    q = torch.cat([torch.ones_like(q[:, :1]), q @ P], 1)
    return (q[:, None, :, None] * a[:, :, None, :]).flatten(2)


def fit(x, y, k):
    X = x[:k].flatten(0, 1)
    Y = y[:k].flatten(0, 1)
    return torch.linalg.solve(
        X.T @ X + k * 0.25 * torch.eye(X.size(-1), device=x.device, dtype=x.dtype),
        X.T @ Y,
    )


class Targets:
    def __init__(self, s):
        raw = dict(np.load(R / "aux.npz"))
        self.frames = raw["frames"]
        self.action = torch.as_tensor(
            action_features(raw["actions"]), device="cuda", dtype=torch.float32
        )
        self.target = torch.as_tensor(
            raw["residual"], device="cuda", dtype=torch.float32
        )
        self.P = torch.as_tensor(basis(s), device="cuda", dtype=torch.float32)
        self.raw = raw
        self.images = np.load(OLD / "frames.npy", mmap_mode="r")
        self.anchor_y = np.load(R / "visual.npy").reshape(4096, 5)
        self.seed = s
        self.actions = np.load(OLD / "data.npz")["cmd"].mean(2)

    def loss(self, r):
        ids = np.random.default_rng(self.seed * 100000 + r.i).choice(
            256, 32, replace=False
        )
        im = pixels(self.frames[ids].reshape(-1, 224, 224, 3))
        # Evaluation mode prevents auxiliary batches changing running statistics.
        r.model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = r.model.encode({"pixels": im[:, None]})["emb"].reshape(-1, 4, 192)
        r.model.train()
        x = design(z.float(), self.action[ids], self.P)
        y = self.target[ids]
        w = fit(x, y, 16)
        return center(x[16:] @ w - y[16:]).square().mean()

    @torch.no_grad()
    def moments(self, r):
        z = extract(r.model, self.images[:1024])
        keep = np.r_[0:512, 768:1024]
        return z[keep].astype(float), self.actions[keep].astype(float)

    @torch.no_grad()
    def risks(self, r):
        # Fit and evaluate disjoint RGB state anchors, one clipped risk per episode.
        state = core.rng_state()
        el = np.r_[512:768, 1024:1280]
        z = extract(r.model, self.images[el]).reshape(-1, 192).astype(float)
        y = self.anchor_y
        target = np.c_[y[:, :4] / 512, np.sin(y[:, 4]), np.cos(y[:, 4])]
        mu = z[:2048].mean(0)
        x = (z - mu) / np.maximum(z[:2048].std(0), 1.0e-8)
        b = target[:2048].mean(0)
        w = np.linalg.solve(
            x[:2048].T @ x[:2048] + np.eye(192), x[:2048].T @ (target[:2048] - b)
        )
        err = (x[2048:] @ w + b - target[2048:]).reshape(-1, 8, 6)
        errors = (
            np.stack(
                [
                    np.linalg.norm(err[:, :, 0:2], axis=-1) * 512 / 80,
                    np.linalg.norm(err[:, :, 2:4], axis=-1) * 512 / 80,
                    np.linalg.norm(err[:, :, 4:6], axis=-1) / 2,
                ],
                2,
            )
            .clip(0, 1)
            .mean(1)
        )
        features = extract(
            r.model, self.frames[256:].reshape(-1, 8, 224, 224, 3)
        ).reshape(-1, 4, 192)
        code = torch.as_tensor(features, device="cuda", dtype=torch.float64)
        X = design(code, self.action[256:].double(), self.P.double())
        Y = self.target[256:].double()
        pred = X[128:] @ fit(X, Y, 128)
        raw = center(pred - Y[128:]).square().mean((1, 2)).cpu().numpy()
        # Decode the object component for a descriptive held-out RGB selection test.
        y = self.raw["y"][384:]
        choice = pred[:, :, 1].argmax(1).cpu().numpy()
        selected = y[np.arange(len(y)), choice, :]
        core.restore_rng(state)
        return dict(
            pusher=errors[:, 0],
            position=errors[:, 1],
            orientation=errors[:, 2],
            object=errors[:, 1:].mean(1),
            action=raw.clip(0, 1),
            rgb_joint=selected[:, 0],
            rgb_object=selected[:, 1],
            unclipped=raw,
        )
