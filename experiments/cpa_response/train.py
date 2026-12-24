"""Multi-horizon residuals under identical proposals. Never train on held-out suffixes."""

from .features import *
import torch.nn as nn
import pandas as pd


def dataset(j, tag):
    num = 57 if tag == "n" else 86
    paths = [D / f"feat{tag}{j}_{i}.npz" for i in range(num)]
    while not all(p.exists() for p in paths):
        time.sleep(2)
    a = [np.load(f) for f in paths]
    ids = np.concatenate([q["ids"] for q in a])
    idx = ids.argsort()
    assert np.array_equal(ids[idx], np.arange(j, 1024 if tag == "n" else 1536, 3))
    data = {k: gpu(np.concatenate([v[k] for v in a])[idx]) for k in a[0].files}
    return data


def center(t):
    return t - t.mean(2, keepdim=True)


def cross(t):
    a = center(t)
    return a - a.mean(1, keepdim=True)


def design(v):
    # Predictor sees no outcomes, state or goal. Preserve horizon causality.
    p = v["p"]
    z = v["z"][:, :, None, None].expand_as(p)
    early = v["early"][:, :, None, None].expand_as(p)
    u = v["u"].flatten(-2)[..., None, :]
    mask = (
        torch.arange(50, device="cuda")[None, :] < gpu([10, 30, 50])[:, None]
    ).float()
    return torch.cat(
        [
            z,
            early,
            p,
            p - z,
            u * mask,
            mask[:, 0:1].expand_as(p[..., :1]) * gpu([0.2, 0.6, 1.0])[:, None],
        ],
        -1,
    )


def network(d):
    net = nn.Sequential(
        nn.Linear(d, 384),
        nn.LayerNorm(384),
        nn.SiLU(),
        nn.Linear(384, 384),
        nn.SiLU(),
        nn.Linear(384, 192),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net.cuda()


def value_cost(a, g):
    return (a[:, :, :, -1] - g[:, None, None]).square().sum(-1)[:, 0]


def preservation(pred, base, target, goal, idx, hit):
    # Use only fitting-disjoint guard roots. Protect witnessed 25-step successes.
    d = value_cost(pred, goal)
    h = value_cost(base, goal)
    win = hit[:, 0] > 0
    host = win.gather(1, idx[:, None].long()).flatten()
    pick = d.argmin(1)
    basepick = h.argmin(1)
    n = torch.arange(len(d), device="cuda")
    return [
        float((pred - target).square().mean() / (base - target).square().mean()),
        int((host & ~win[n, pick]).sum()),
        int((host & ~win[n, basepick]).sum()),
        int(win[n, pick].sum()),
        int(win[n, basepick].sum()),
    ]


def learn(j, method, n, a):
    torch.manual_seed(15120 + j)
    # Guard is part of development, separate from calibration and test.
    tr = n["ids"] >= 544
    guard = (n["ids"] >= 448) & ~tr
    pair = a["ids"] < 800
    x0 = design(n)
    x1 = design(a)
    fit = torch.cat([x0[tr].flatten(0, 2), x1[pair].flatten(0, 2)])
    mu = fit.mean(0)
    sd = fit.std(0).clamp_min(0.005)
    X = (x0 - mu) / sd
    P = (x1 - mu) / sd
    pred = n["p"]
    y = n["y"]
    q = a["p"]
    r = a["y"]
    e0 = y[tr] - pred[tr]
    e1 = r[pair] - q[pair]
    net = network(X.size(-1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    XT = X[tr]
    PT = P[pair]
    scales = [
        fn(e1).square().mean((0, 1, 2, 4)).clamp_min(1e-6)[:, None]
        for fn in (lambda x: x, center, cross)
    ]
    logs = []
    for step in range(600):
        i = torch.randint(len(XT), (16,), device="cuda")
        k = torch.randint(len(PT), (16,), device="cuda")
        out = net(torch.cat([XT[i], PT[k]], 1))
        un = out[:, :1] - e0[i]
        up = out[:, 1:] - e1[k]
        loss = ((un.square() + up.square()) / scales[0]).mean()
        if method == "C":
            loss = loss + 2 * (center(up).square() / scales[1]).mean()
        if method in ("D", "G"):
            ce = cross(up) if method == "D" else cross(out[:, 1:] - e1[k].flip(1))
            loss = loss + 2 * (ce.square() / scales[2]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0:
            logs.append(float(loss))
    net.eval()
    with torch.no_grad():
        dn = net(X)
        da = net(P)
        gates = []
        for b in [1, 0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0]:
            ck = preservation(
                pred[guard] + dn[guard] * b,
                pred[guard],
                y[guard],
                n["g"][guard],
                n["idx"][guard],
                n["hit"][guard],
            )
            gates.append([b, *ck])
        accepted = next(
            b
            for b, ratio, h0, h1, s0, s1 in gates
            if ratio <= 1.01 and h0 <= h1 and s0 >= s1
        )
        print(j, method, logs, accepted, gates)
        torch.save(
            dict(weights=net.state_dict(), mu=mu, sd=sd, alpha=accepted),
            D / f"predict{j}{method}.pt",
        )
        save(
            D / f"delta{j}{method}.npz",
            nat=dn.cpu().numpy(),
            paired=da.cpu().numpy(),
            loss=logs,
            gate=gates,
            alpha=accepted,
        )


def metrics(j, n, a):
    dec = np.load(B / f"decoder{9501+j}_100.npz")
    W = gpu(dec["D"])
    c = gpu(dec["c"])

    def physical(s):
        return torch.cat([s[..., :4], s[..., 4:5].sin(), s[..., 4:5].cos()], -1)

    rows = []
    for method in "ABCDEG":
        code = "D" if method == "E" else method
        file = None if method == "A" else np.load(D / f"delta{j}{code}.npz")
        for group, dat, idx in [
            ("natural", n, n["ids"] < 256),
            ("object", a, (a["ids"] >= 800) & (a["ids"] < 1024)),
            ("pusher", a, (a["ids"] >= 1024) & (a["ids"] < 1280)),
            ("background", a, a["ids"] >= 1280),
        ]:
            p = dat["p"][idx]
            y = dat["y"][idx]
            alpha = float(file["alpha"]) if method == "E" else 1
            pred = (
                p
                if file is None
                else p
                + alpha * gpu(file["nat" if group == "natural" else "paired"])[idx]
            )
            obs = physical(dat["state"][idx])
            est = pred @ W + c
            for kind, fn in [
                ("full", lambda t: t),
                ("action", center),
                ("interaction", cross),
            ]:
                if kind == "interaction" and group == "natural":
                    continue
                for label, q, v in [
                    ("latent", pred, y),
                    ("pusher", est[..., :2], obs[..., :2]),
                    ("block", est[..., 2:4], obs[..., 2:4]),
                    ("angle", est[..., 4:6], obs[..., 4:6]),
                ]:
                    A = fn(q)
                    V = fn(v)
                    err = (A - V).square().mean((1, 2, 4)).cpu().numpy()
                    energy = V.square().mean((1, 2, 4)).cpu().numpy()
                    dot = (A * V).sum(-1)
                    sign = (
                        ((dot > 0) & (V.norm(dim=-1) > 1e-4)).sum((1, 2)).cpu().numpy()
                    )
                    valid = (V.norm(dim=-1) > 1e-4).sum((1, 2)).cpu().numpy()
                    ids = dat["ids"][idx].cpu().numpy().astype(int)
                    for h, r in enumerate((1, 3, 5)):
                        contact = (
                            (dat["contact"][idx][..., : r * 5] > 0)
                            .any((1, 2, 3))
                            .cpu()
                            .numpy()
                        )
                        rows.extend(
                            (j, method, group, kind, label, r, i, alpha, e, u, s, v, t)
                            for i, e, u, s, v, t in zip(
                                ids,
                                err[:, h],
                                energy[:, h],
                                sign[:, h],
                                valid[:, h],
                                contact,
                            )
                        )
    pd.DataFrame(
        rows,
        columns="fit method group kind axis horizon root alpha err energy sign valid contact".split(),
    ).to_csv(D / f"metric{j}.csv.gz", index=False)


def run(j):
    receive(f"response_train{j}")
    n = dataset(j, "n")
    a = dataset(j, "p")
    for method in "BCDG":
        learn(j, method, n, a)
    metrics(j, n, a)


if __name__ == "__main__":
    run(int(sys.argv[1]))
