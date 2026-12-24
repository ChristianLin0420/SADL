"""Fixed exploratory budget, six variants. No development-label based fitting."""

import os, numpy as np, torch, sys, time
from pathlib import Path
from experiments.cpa_reset.host import receive

B = Path(os.environ["B"])


def inputs(j):
    numbers = np.arange(j, 512, 3)
    while not all((B / f"tap{j}_{k}.npz").exists() for k in range(0, 256, 16)):
        time.sleep(2)
    time.sleep(1)
    taps = [np.load(B / f"tap{j}_{k}.npz") for k in range(0, 256, 16)]

    def cat(key):
        return np.concatenate([a[key] for a in taps])

    ids = cat("ids")
    tr = ids // 6 % 4 != 3
    assert set(ids) == set(numbers)
    pp = []
    aa = []
    hh = []
    for i in dict.fromkeys(ids):
        a = np.load(B / f"root{i}.npz")
        pp.append(a["pred"][:, :, -1])
        aa.append(a["commands"].reshape(-1, 16, 50))
        hh.append(
            a["hits"] > 0
            if i // 6 % 4 != 3
            else np.zeros_like(a["idx"][:, None]).repeat(16, 1)
        )
    assert np.array_equal(
        ids,
        np.repeat(
            list(dict.fromkeys(ids)), [1 + (k >= 256) for k in dict.fromkeys(ids)]
        ),
    )
    return ids, tr, cat, np.concatenate(pp), np.concatenate(aa), np.concatenate(hh)


def whiten(x, train, d):
    mu = train.mean(0)
    s, V = np.linalg.eigh(np.cov(train.T))
    A = V[:, -d:] / np.sqrt(s[-d:] + 0.01 * s.mean())
    return (x - mu) @ A


def train(j, early):
    receive(f"choice_fit{j}_{early}")
    ids, tr, cat, pred, act, h = inputs(j)
    t = time.time()

    def basis(key, d):
        x = cat(key)
        g = cat(key + "goal")
        end = cat(key + "end")
        r = np.concatenate([x[tr], g[tr], end[tr].reshape(-1, 192)])
        return [whiten(v, r, d) for v in (x, g, end, pred)]

    # All methods see the full code, goal, commands and predicted host output.
    z = cat("code")
    g = cat("codegoal")
    tap = "enc" if early == 1 else "cls6"
    x, y, e, _ = basis("enc", 32)
    extra, extra_g, *_ = basis(tap if early else "code", 64)

    def rep(q):
        return np.repeat(q[:, None], 16, axis=1)

    def norm(q):
        r = q[tr].reshape(-1, q.shape[-1])
        return (q - r.mean(0)) / r.std(0).clip(1e-6)

    def tensor(q):
        return torch.as_tensor(q, device="cuda", dtype=torch.float)

    X = tensor(
        np.concatenate(
            [rep(norm(v)) for v in (z, g, extra, extra_g)] + [norm(pred), norm(act)], -1
        )
    )
    Y = tensor(e)
    G = tensor(y[:, None])
    H = tensor(h)
    train = torch.as_tensor(tr, device="cuda")
    runs = (
        ["mse", "contrast", "ordinal", "margin", "shuffle"]
        if early in (0, 1)
        else ["mse"]
    )
    out = dict(ids=ids, target=e, goal=y)
    for method in runs:
        torch.manual_seed(9604 + j)
        net = torch.nn.Sequential(
            torch.nn.Linear(X.size(-1), 256),
            torch.nn.SiLU(),
            torch.nn.Linear(256, 192),
            torch.nn.SiLU(),
            torch.nn.Linear(192, 32),
        ).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
        X0 = X[train]
        Y0 = Y[train]
        G0 = G[train]
        H0 = H[train]
        if method == "shuffle":
            # Destroy pose correspondence inside training pairs, keeping the command index.
            ix = np.arange(len(X0))
            pair = np.flatnonzero(ids[tr] >= 256)
            ix[pair] = pair.reshape(-1, 2)[:, ::-1].flatten()
            Y0 = Y0[ix]
        for step in range(400):
            ind = torch.randint(len(X0), (48,), device="cuda")
            o = net(X0[ind])
            err = o - Y0[ind]
            loss = err.square().mean()
            if method == "contrast":
                loss = loss + (err - err.mean(1, keepdim=True)).square().mean()
            if method in ("ordinal", "margin"):
                # Supplement endpoint loss with observed binary preferences.
                cost = (o - G0[ind]).square().mean(2)
                diff = cost[:, None, :] - cost[:, :, None]
                ok = (H0[ind, :, None] > H0[ind, None, :]).float()
                pen = (
                    torch.nn.functional.softplus(-diff)
                    if method == "ordinal"
                    else (1 - diff).relu()
                )
                loss = loss + (pen * ok).sum() / ok.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out[method] = net(X).cpu().numpy()
        torch.save(net.state_dict(), B / f"network{j}_{early}_{method}.pt")
        print(j, early, method, float(loss), time.time() - t)
    np.savez(B / f"fit{j}_{early}.npz", **out)


if __name__ == "__main__":
    train(*map(int, sys.argv[1:]))
