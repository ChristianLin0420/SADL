"""Train the affine outcome decoder only on historical data. No access to new banks."""

import sys
from .common import *
from torch import nn
from experiments.cpa_margin.frozen import commands, fit, R, J


def hist(s, k):
    return np.load((M if s < 7530 else D) / f"{s}_{k}.npz")


def design(a, goal, ctx):
    return torch.cat(
        [
            T(commands(a)),
            torch.cat([goal, T(ctx).flatten(1)], 1)[:, None].expand(-1, 32, -1),
        ],
        -1,
    )


def old(s, k):
    return T(np.load(D / f"{s}_old_{k}.npy"))


def net(n):
    return nn.Sequential(
        nn.Linear(n, 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, 4 * 193),
    ).cuda()


def execute(x, f):
    return (x[..., 1:] * f[:, None, None, :]).sum(-1) + x[..., 0]


def phi(x, w, h):
    out = h(((x - w["mu"]) / w["sd"]).clamp(-6, 6)).reshape(len(x), 32, 4, 193)
    return torch.cat([out[..., :1], out[..., 1:] / 192**0.5], -1)


def fithead(s, k, kind):
    torch.manual_seed(s)
    o = old(s, k)
    z = o[0, :256]
    n = T(hist(s, k)["n"][:576])
    v = np.load(fit.D / "fit.npz")
    d = np.load(R / "train.npz")
    zn = n[:, 2]
    zm = z[:, :2].flatten(0, 1)
    src = torch.cat([zm, zn])
    center = src.mean(0)
    scale = src.std(0).clamp_min(0.01)
    f = (src - center) / scale
    xm = design(d["actions"], z[:, 2], np.zeros((256, 10, 2))).repeat_interleave(2, 0)
    xn = design(v["actions"][:576], n[:, 3], v["context"][:576])
    x = torch.cat([xm, xn])

    def targets(y, rgb, target):
        # Success, agent displacement relative to goal, and object proximity.
        return np.concatenate(
            [y[..., 0:1], (rgb[..., :2] - target[:, None, :2]) / 100, y[..., 1:2]], -1
        )

    y = T(
        np.concatenate(
            [
                targets(
                    d["labels"].reshape(512, 32, 3),
                    d["rgb"].reshape(512, 32, 5),
                    d["target"].repeat(2, 0),
                ),
                targets(
                    v["labels"][:576, :, [0, 2]], v["visible"][:576], v["target"][:576]
                ),
            ]
        )
    )
    if kind == "natural":
        x = x[512:]
        y = y[512:]
        f = f[512:]
        center = zn.mean(0)
        scale = zn.std(0).clamp_min(0.01)
        f = (zn - center) / scale
    w = dict(
        center=center, scale=scale, mu=x.mean((0, 1)), sd=x.std((0, 1)).clamp_min(0.01)
    )
    h = net(x.shape[-1])
    opt = torch.optim.AdamW(h.parameters(), lr=0.001, weight_decay=0.01)
    for it in range(544):
        j = torch.randint(len(x), (32,), device="cuda")
        yhat = execute(phi(x[j], w, h), f[j])
        loss = ((yhat - y[j]).square() * T([1, 0.1, 0.1, 0.3])).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        # Protect exactly 16 fixed linear pusher prediction functions.
        selected = phi(x[:16:2], w, h)[:, 5, 1:3, 1:].flatten(0, 1)
        assert torch.linalg.matrix_rank(selected) == 16
        w.update(C=selected, model=h.state_dict())
        if k == "B":
            b = T(hist(s, "cls")["n"][:576, 2])
            b = torch.cat([o[1, :256, :2].flatten(0, 1), b])
            w.update(hmu=b.mean(0), hsd=b.std(0).clamp_min(0.01))
    torch.save(w, D / f"{s}_{k}_{kind}.pt")
    print(k, kind, float(loss.detach()), flush=True)


def restore(s, k, kind="pool"):
    w = torch.load(D / f"{s}_{k}_{kind}.pt", weights_only=True)
    h = net(w["mu"].numel())
    h.load_state_dict(w["model"])
    return w, h.requires_grad_(False).eval()


def main(s, keys):
    setup(f"{s}_head_{keys[0]}")
    for k in keys:
        fithead(s, k, "pool")
        if k == "B":
            fithead(s, k, "natural")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
