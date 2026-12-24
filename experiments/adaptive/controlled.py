"""Common-command matched optimization. Truth enters the initialization stress only."""

from .mechanism import *
from .transfer import receipt
from mh_peira_svreg.direction import retract
import torch, json, time
from mh_peira_svreg.adaptive import polar

cases = ["sym", "asym", "shift"]
labels = [
    "fixed_H1",
    "fixed_previous",
    "pooled_H1",
    "adaptive_H1",
    "adaptive_spectral",
    "adaptive_CPA",
    "oracle_H1",
    "oracle_spectral",
    "oracle_CPA",
    "oracle_reverse",
    "direct_relative",
    "direct_gain",
]
seeds = range(18200, 18264)


def dev(a):
    return torch.as_tensor(np.asarray(a), device="cuda", dtype=torch.float64)


def setup(case):
    d, j, l, h, t, s = law(case)
    masks = []
    anchors = []
    direct = []
    for seed in seeds:
        vals = np.load(E / "cal" / f"{seed}.npz")
        arms = vals["arms"]
        for key in labels:
            frame, method = key.split("_")
            anchors.append(
                {
                    "oracle": [U] * 4,
                    "fixed": [arms[0].T] * 4,
                    "adaptive": arms.transpose(0, 2, 1),
                    "pooled": [arms[-1].T] * 4,
                    "direct": [arms[-1].T] * 4,
                }[frame]
            )
            m = np.zeros(h.shape)
            if method in ["spectral", "CPA", "previous", "reverse"]:
                if frame == "oracle":
                    if case == "sym":
                        m = np.diag(
                            [0.0, 0.0, 1.0, 1.0]
                            if method == "reverse"
                            else [1.0, 1.0, 0.0, 0.0]
                        )
                    else:
                        v = solution(target)[0]
                        m = np.diag(
                            [0.1, 0.1]
                            if method == "spectral"
                            else v if method == "CPA" else v[::-1]
                        )
                else:
                    m = vals[case + method]
            masks.append(m)
            direct.append(vals["rel" if method == "relative" else "direct"].T)
    return dev(anchors), dev(masks), dev(direct)


def fit(case, profile=False):
    d, j, l, h, t, sig = map(dev, law(case))
    a, u, v, f = map(dev, [A, U, V, F])
    anchors, M, ref = setup(case)
    n = len(M)
    B = 512
    idx = torch.arange(len(seeds), device="cuda").repeat_interleave(len(labels))
    direct = torch.arange(n, device="cuda") % len(labels) >= len(labels) - 2
    w = torch.cat(
        [anchors[:, 0], (np.cos(0.01) * f + np.sin(0.01) * v).expand(n, 2, 6)], 1
    )
    w[direct, 2:] = ref[direct]
    w = retract(w, anchors[:, 0])
    head = torch.cat([w @ a @ w.mT, w @ d], -1)
    gen = torch.Generator(device="cuda").manual_seed(182431)
    rand = lambda k: torch.randn(
        len(seeds), B, k, generator=gen, device="cuda", dtype=torch.double
    )
    records = []
    eye = dev(np.eye(2))
    for step in range(1601):
        if step in (0, 100, 200, 400, 800, 1200, 1600):
            sv = torch.linalg.svdvals(w[:, 2:, 2:4]).square()
            lag = (head - torch.cat([w @ a @ w.mT, w @ d], -1)).norm(dim=(1, 2))
            stats = (
                torch.stack(
                    [
                        sv[:, 1],
                        sv[:, 0],
                        (w @ u.T).square().sum((1, 2)) / 2,
                        (w @ v.T).square().sum((1, 2)) / 2,
                        lag,
                        (w @ w.mT - dev(np.eye(4))).abs().amax((1, 2)),
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
            assert np.isfinite(stats).all() and stats[:, -1].max() < 1e-9
            for i, q in enumerate(stats):
                records.append(
                    [
                        case,
                        seeds[i // len(labels)],
                        labels[i % len(labels)],
                        "profile" if profile else "joint",
                        step,
                        *q,
                        int(q[0] > cut),
                    ]
                )
        if step == 1600:
            break
        anchor = anchors[:, step // 400]
        if step and step % 400 == 0:
            w = retract(w, anchor)
            head = torch.cat([w @ a @ w.mT, w @ d], -1)
        w.requires_grad_()
        if profile:
            yx, ya, xh, yh = a, d, j, l
            base = 0
        else:
            x, z, cmd, eps = rand(6), rand(len(h)), rand(2), rand(6)
            c = (x @ ((u - v).T)).square().sum(-1, keepdim=True) < -4 * np.log(0.95)
            y = x @ a + cmd @ (d.T - p * v) + c * cmd @ v + z @ t.T + eps @ sig.T
            hist = x @ j + z @ h.T
            cov = lambda i, k: (i.mT @ k / B)[idx]
            yx, ya, xh, yh = cov(y, x), cov(y, cmd), cov(x, hist), cov(y, hist)
            inputs = torch.cat([x, cmd], -1)
            mat = torch.nn.functional.pad(w, (0, 2, 0, 2))
            mat[:, 4:, 6:] = eye
            gram = mat @ cov(inputs, inputs) @ mat.mT
            base = (w @ cov(y, y) * w).sum()
        targethead = torch.cat([w @ yx @ w.mT, w @ ya], -1)
        if profile:
            head = targethead.detach()
        head.requires_grad_()
        loss = (
            base
            + ((head if profile else head @ gram) - 2 * targethead).mul(head).sum()
            - beta * ((w @ (yx - yh @ M @ xh.mT)) * w).sum()
        )
        gw, gh = torch.autograd.grad(loss, (w, head))
        with torch.no_grad():
            head = head - 0.2 * gh
            g = gw[:, 2:] - (gw[:, 2:] @ w.mT) @ w
            r = w[:, 2:] - 0.2 * g
            r[direct] = w[direct, 2:]
            r = r - (r @ anchor.mT) @ anchor
            G = r @ r.mT
            tr = G[:, 0, 0] + G[:, 1, 1]
            det = (G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1].square()).sqrt()
            inv = ((tr + det)[:, None, None] * eye - G) / (det * (tr + 2 * det).sqrt())[
                :, None, None
            ]
            w = torch.cat([anchor, inv @ r], 1)
    np.savez_compressed(
        E / f"{case}_{int(profile)}.npz",
        encoder=w.cpu().numpy(),
        head=head.cpu().numpy(),
        masks=M.cpu().numpy(),
        methods=labels,
    )
    return records


if __name__ == "__main__":
    (E / "controlled_device.json").write_text(json.dumps(receipt()))
    tic = time.time()
    rows = []
    for case in cases:
        for prof in [False, True]:
            rows += fit(case, prof)
            pd.DataFrame(
                rows,
                columns="case seed method fit step low high arm object lag orth both".split(),
            ).to_csv(E / "controlled.csv.gz", index=False)
            print(case, prof, time.time() - tic, flush=True)
