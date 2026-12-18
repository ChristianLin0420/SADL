from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from experiments.preservation.study import receipt, write_json
from .env import twins, sample
from experiments.allocation.design import read


def tensor(seq):
    return torch.as_tensor(np.stack(seq), device="cuda", dtype=torch.float32)


def fit(x, y, kind):
    n, frames, k = x.shape
    g = torch.Generator(device="cuda").manual_seed(444)
    p = [
        torch.nn.Parameter(t)
        for t in (
            torch.randn(n, k, 32, device="cuda", generator=g) / k**0.5,
            torch.zeros(n, 1, 32, device="cuda"),
            torch.randn(n, 32, y.size(-1), device="cuda", generator=g) / 32**0.5,
            torch.zeros(n, 1, y.size(-1), device="cuda"),
        )
    ]

    def net(v):
        return torch.tanh(v @ p[0] + p[1]) @ p[2] + p[3]

    opt = torch.optim.Adam(p, lr=0.009)
    ix = torch.arange(n, device="cuda")[:, None]
    pos = (
        (1 - y.mean(1, keepdim=True)) / y.mean(1, keepdim=True).clamp_min(0.001)
        if kind == "contact"
        else None
    )
    for i in range(600):
        t = torch.randint(frames, (n, 256), generator=g, device="cuda")
        pred = net(x[ix, t])
        yr = y[ix, t]
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                pred, yr, pos_weight=pos, reduction="none"
            )
            if kind == "contact"
            else (yr - pred).square()
        )
        opt.zero_grad()
        loss.mean((1, 2)).sum().backward()
        opt.step()
    return net


def run(case, method, root):
    folder = root / case
    n = 32
    seeds = list(range(7200, 7200 + n))
    assert read(folder / "receipt.json")["seeds"][:n] == seeds
    radii = [r["radius"] for r in read(folder / (method + ".json"))["metrics"][:n]]
    w = {k: tensor(v[:n]) for k, v in np.load(folder / (method + ".npz")).items()}
    enc = w["encoder"].mT
    tr, ev = [
        [sample(s, case, r, o, 16) for s, r in zip(seeds, radii)] for o in (51, 52)
    ]
    z = tensor([d["observations"] for d in tr]) @ enc[:, None]
    y = tensor([d["states"] for d in tr])[:, :, :, :4]
    f = z.flatten(1, 2)
    target = y.flatten(1, 2)
    mu = f.mean(1, keepdim=True)
    B = torch.linalg.lstsq(f - mu, target - target.mean(1, keepdim=True)).solution
    nonlinear = fit(f, target, "probe")
    classifier = fit(
        z[:, :, :-1].flatten(1, 2),
        tensor([d["contacts"] for d in tr]).reshape(n, -1, 1),
        "contact",
    )
    inputs = torch.cat([z[:, :, :-1], tensor([d["actions"] for d in tr])], -1)
    refit = fit(inputs.flatten(1, 2), z[:, :, 1:].flatten(1, 2), "refit")
    inputs, u, tt, groups = zip(*(twins(d, s, case) for d, s in zip(ev, seeds)))
    start = tensor(inputs) @ enc
    labels = np.stack(groups)
    action = tensor(u)
    A = tensor([d["mixing"] for d in tr]).mT @ enc

    def predict(v):
        return (
            torch.tanh(v @ w["first"].mT + w["b1"][:, None]) @ w["second"].mT
            + w["b2"][:, None]
        )

    with torch.no_grad():
        prob = classifier(start).squeeze(-1).cpu().numpy()
        ap = [average_precision_score(g == 0, p) for g, p in zip(labels, prob)]
        outputs = []
        for name, fn in [
            ("oracle", None),
            ("encoded", None),
            ("predicted", predict),
            ("refit", refit),
            ("true_nonlinear", None),
            ("pred_nonlinear", predict),
        ]:
            h = start.repeat_interleave(4, 1)
            for j in range(5):
                if fn:
                    h = fn(torch.cat([h, action[:, :, :, j].flatten(1, 2)], -1))
                if j not in [0, 4]:
                    continue
                state = tensor([v[j + 1] for v in tt]).flatten(1, 2)
                raw = state @ A if fn is None else h
                yhat = (
                    state[:, :, :4]
                    if name == "oracle"
                    else (nonlinear(raw) if "nonlinear" in name else raw @ B)
                )

                def diff(t):
                    v = t.reshape(n, -1, 2, 2, 4)
                    return (v[:, :, :, 0] - v[:, :, :, 1]) / 0.2

                delta = diff(yhat)
                err = (delta - diff(state[:, :, :4]))[:, :, :, 2:].square().sum(
                    (2, 3)
                ) / 0.245
                gain = (delta[:, :, 0, 2] + delta[:, :, 1, 3]) / 0.7
                for group, label in enumerate(["hit", "near", "far"]):
                    mask = tensor(labels == group)
                    for i, (v, e) in enumerate(
                        zip(
                            *[
                                ((a * mask).sum(1) / mask.sum(1)).tolist()
                                for a in [gain, err]
                            ]
                        )
                    ):
                        outputs.append(
                            dict(
                                seed=seeds[i],
                                case=case,
                                method=method,
                                stage=name,
                                h=j + 1,
                                group=label,
                                gain=v,
                                error=e,
                                contact_ap=ap[i],
                                prevalence=float((labels[i] == 0).mean()),
                            )
                        )
    print(
        case,
        method,
        np.mean(ap),
        [
            round(
                np.mean(
                    [
                        r["gain"]
                        for r in outputs
                        if r["stage"] == k and r["h"] == 1 and r["group"] == "hit"
                    ]
                ),
                4,
            )
            for k in [
                "oracle",
                "encoded",
                "predicted",
                "refit",
                "true_nonlinear",
                "pred_nonlinear",
            ]
        ],
        flush=True,
    )
    return outputs


if __name__ == "__main__":
    dev = receipt()
    root = Path("../../allocation/raw")
    data = []
    for case in ["scarce", "joint", "easy", "background"]:
        for m in ["H1", "CheckCPA"]:
            data.extend(run(case, m, root))
            write_json("../localization.json", dict(device=dev, records=data))
