"""Shared-command full free-plane optimization, exact or stochastic moments."""

from .estimate import *
from .plan import cut
from .train import receipt
import json
import torch
import time

names = "H1 uniform scalar hard budget spectral raw empirical strict sham reverse oracle".split()
bs = [0.35, 0.395, 0.4, 0.402, 0.406, 0.41, 0.43]
steps = 1600


def run(kind, pilot=False):
    rng = torch.Generator(device="cuda").manual_seed(780105)
    device = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.float64)
    records = []
    params = []
    masks = []
    anchors = []
    for seed in range(16):
        mats = np.load(E / "masks" / f"{seed}.npz")
        for b in bs:
            for name in names:
                params.append((seed, b, name))
                masks.append(mats[name])
                anchors.append(mats["anchor"].T @ mats["obs"].T)
    M = device(np.array(masks))
    N = len(M)
    values = device(bs)
    select = (
        torch.arange(len(bs), device="cuda").repeat_interleave(len(names)).repeat(16)
    )
    a, u, v, f = map(device, (A, U, V, F))
    D = 0.35 * u.T + p * v.T + values.sqrt()[:, None, None] * f.T
    I = device(np.eye(6))
    sig = torch.linalg.cholesky(I - a @ a.T - D @ D.mT - p * (1 - p) * v.T @ v)
    XH = torch.cat([np.sqrt(0.4) * f.T, 0.5 * v.T], -1)
    YH = a @ XH
    A0 = u.expand(N, 2, 6)
    w = torch.cat([A0, (np.cos(0.01) * f + np.sin(0.01) * v).expand(N, 2, 6)], 1)
    if pilot:
        A0 = device(np.array(anchors))
        w = retract(w, A0)
    head = torch.cat([w @ a @ w.mT, w @ D[select]], -1)
    batch = 512
    seedid = torch.arange(16, device="cuda").repeat_interleave(len(bs) * len(names))
    mid = seedid * len(bs) + select
    rand = lambda k: torch.randn(
        16, batch, k, device="cuda", generator=rng, dtype=w.dtype
    )
    eye2 = device(np.eye(2)).expand(N, 2, 2)
    start = time.time()
    for step in range(steps + 1):
        if step in (0, 25, 100, 200, 400, 800, 1200, steps):
            s = torch.linalg.svdvals(w[:, 2:, 2:4]).square()
            stats = (
                torch.stack(
                    [
                        s.mean(1),
                        s.min(1).values,
                        s.max(1).values,
                        (w @ w.mT - device(np.eye(4))).abs().amax((1, 2)),
                        (head - torch.cat([w @ a @ w.mT, w @ D[select]], -1)).norm(
                            dim=(1, 2)
                        ),
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
            assert stats[:,3].max()<1.e-10, "anchor drift"
            for (seed, b, key), (avg, low, high, err, lag) in zip(params, stats):
                records.append(
                    dict(
                        seed=seed,
                        b=b,
                        method=key,
                        step=step,
                        fit=kind,
                        obj=avg,
                        low=low,
                        high=high,
                        orth_error=err,
                        lag=lag,
                        both=float(low > cut),
                    )
                )
        if step == steps:
            break
        w.requires_grad_()
        if kind == "stochastic":
            x, cmd, eps, z = rand(6), rand(2), rand(6), rand(4)
            B = torch.cat(
                [
                    np.sqrt(0.4) * x[:, :, 4:] + np.sqrt(0.6) * z[:, :, :2],
                    0.5 * x[:, :, 2:4] + np.sqrt(0.75) * z[:, :, 2:],
                ],
                2,
            )
            C = (
                (x[:, :, :2] - x[:, :, 2:4]).square().sum(2, keepdim=True)
                < -4 * np.log1p(-p)
            ).double()
            y = (
                (x @ a.T + cmd @ (0.35 * u) + C * cmd @ v)[:, None]
                + (cmd @ f)[:, None] * values.sqrt()[None, :, None, None]
                + eps[:, None] @ sig.mT
            )
            yy = y.flatten(0, 1)
            yx = (yy.mT @ x.repeat_interleave(len(bs), 0) / batch)[mid]
            ya = (yy.mT @ cmd.repeat_interleave(len(bs), 0) / batch)[mid]
            yh = (yy.mT @ B.repeat_interleave(len(bs), 0) / batch)[mid]
            xh = (x.mT @ B / batch)[seedid]
            inputs = torch.cat([x, cmd], -1)
            cov = (inputs.mT @ inputs / batch)[seedid]
            cy = (yy.mT @ yy / batch)[mid]
            zmat = torch.nn.functional.pad(w, (0, 2, 0, 2))
            zmat[:, 4:, 6:] = eye2
            gram = zmat @ cov @ zmat.mT
            total = (w @ cy * w).sum((1, 2))
        else:
            yx, ya, yh, xh = a, D[select], YH, XH
        target = torch.cat([w @ yx @ w.mT, w @ ya], 2)
        if kind == "profile":
            head = target.detach()
        head.requires_grad_()
        loss = (
            head * (head @ gram if kind == "stochastic" else head) - 2 * target * head
        ).sum((1, 2))
        if kind == "stochastic":
            loss = loss + total
        # Known identity population noise moment, sampled cross numerator.
        loss -= beta * ((w @ (yx - yh @ M @ xh.mT)) * w).sum((1, 2))
        gw, gh = torch.autograd.grad(loss.sum(), (w, head))
        with torch.no_grad():
            head = head - 0.2 * gh
            g = gw[:, 2:] - (gw[:, 2:] @ w.mT) @ w
            free = w[:, 2:] - 0.2 * g
            if pilot:
                free = free - (free @ A0.mT) @ A0
            # Closed two-row polar retraction.
            gram2 = free @ free.mT
            tr = gram2.diagonal(dim1=1, dim2=2).sum(1)
            det = (gram2[:, 0, 0] * gram2[:, 1, 1] - gram2[:, 0, 1].square()).sqrt()
            inv = ((tr + det)[:, None, None] * eye2 - gram2) / (
                det * (tr + 2 * det).sqrt()
            )[:, None, None]
            w = torch.cat([A0, inv @ free], 1)
    np.savez_compressed(
        E / (("pilot_" if pilot else "") + kind + ".npz"),
        encoder=w.cpu().numpy(),
        head=head.cpu().numpy(),
        b=bs,
        methods=names,
    )
    print(kind, time.time() - start, flush=True)
    return records


if __name__ == "__main__":
    (E / "controlled_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    records = []
    for kind in ("profile", "joint", "stochastic"):
        records += run(kind)
        pd.DataFrame(records).to_csv(E / "controlled.csv.gz", index=False)
