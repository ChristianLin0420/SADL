"""Protected return directions and exact nonlinear re-evaluation on fixed action menus."""

from .reader import *
from .direction import solve, atom, payoff
from scipy.optimize import minimize


def cpu(a):
    return a.detach().cpu().numpy()


def tt(a):
    return torch.as_tensor(a, dtype=torch.float32, device="cuda")


def orient(mat):
    s = torch.linalg.eigh(mat.T @ mat)[1]
    return s.flip(1)


def bases(d):
    z = d["z"][:, 0].double()
    state = d["x"].double()
    y = torch.stack(
        [*state[:, :4].T, torch.sin(state[:, 4]), torch.cos(state[:, 4])], 1
    )
    y = (y - y.mean(0)) / y.std(0).clamp_min(1e-6)
    z = z - z.mean(0)
    P = torch.linalg.solve(z.T @ z + torch.eye(z.size(1), device="cuda"), z.T @ y)
    Q = torch.linalg.qr(P)[0]
    N = orient(z - (z @ Q) @ Q.T)[:, :32]
    B = orient(z)[:, :32]
    im = d["im"][:, 0].double()
    c = im.mean(0)
    L = orient(im - c)[:, :64]
    assert (P.T @ N).abs().max() < 1e-5
    return dict(
        P=P.float(),
        N=N.float(),
        B=B.float(),
        L=L.float(),
        c=c.float(),
        threshold=(d["z"][:, 0] - d["z"][:, 1]).square().mean(1).quantile(0.25),
    )


def earlier(d, b):
    return F.normalize((d["im"][:, 0] - b["c"]) @ b["L"], dim=-1)


def swap(x):
    return x.reshape(len(x) // 2, 2, *x.shape[1:]).flip(1).reshape_as(x)


def vjp(m, net, d):
    # one independent copy of the start code per candidate, for per-plan derivatives
    z = d["z"]
    n = len(z)
    k = 8
    x = z[:, :1].expand(-1, k, -1).clone().requires_grad_()
    p = roll(m, x, d["a"])
    zz = torch.stack([x.reshape(-1, 192), z[:, 1].repeat_interleave(k, 0)], 1)
    out = (
        net(
            zz,
            d["im"].repeat_interleave(k, 0),
            d["a"].reshape(n * k, 1, 25, 2),
            p.reshape(n * k, 1, 192),
        )[0].reshape(n, k)
        * 6
    )
    g = torch.autograd.grad(out.sum(), x)[0]
    return out.detach(), g


def derivative(m, net, d, b):
    v = [vjp(m, net, batch(d, slice(i, i + 128))) for i in range(0, len(d["z"]), 128)]
    s, g = map(torch.cat, zip(*v))
    assert torch.isfinite(g).all()
    h = g @ b["N"]
    norm = h.norm(dim=-1, keepdim=True).clamp_min(1)
    u = g @ b["B"]
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1)
    return s, h / norm, earlier(d, b), norm.squeeze(-1), u


def gradient(s, d, phi, y):
    p = s.softmax(1)
    w = p * (y - (p * y).sum(1, keepdim=True))
    return (w[:, :, None] * d).sum(1)[:, :, None] * phi[:, None]


def moments(arr, y, n):
    s, d, x, *_ = arr
    G = gradient(s, d, x, y)
    S = gradient(s[n:], d[n:], swap(x[n:]), y[n:])
    return cpu(
        torch.stack([G[:n].mean(0), G[n:].mean(0), (G[n:] - S).mean(0) / 2])
    ).astype("d")


def frob(M):
    f = M.reshape(3, -1)
    A = f @ f.T
    A /= max(np.max(abs(A)), 1e-16)
    res = minimize(
        lambda w: w @ A @ w,
        np.ones(3) / 3,
        method="SLSQP",
        bounds=[(0, 1)] * 3,
        constraints=dict(type="eq", fun=lambda w: w.sum() - 1),
        tol=1e-12,
    )
    assert res.success
    h = (res.x @ f).reshape(M.shape[1:])
    return h / max(np.linalg.norm(h, ord="nuc"), 1e-14)


def learn(m, net, d, b, seed):
    # use the disjoint second half of each domain
    take = torch.cat([torch.arange(512, 1024), torch.arange(2048, 3072)])
    d = batch(d, take)
    s, h, x, scale, u = derivative(m, net, d, b)
    y = d["y"]
    n = 512
    M = moments((s, h, x), y, n)
    H, r = solve(M)
    rng = np.random.default_rng(seed)
    v = rng.normal(size=H.shape)
    shuffle = x.clone()
    shuffle[n:] = swap(x[n:])
    shuffled, _ = solve(moments((s, h, shuffle), y, n))
    unprotected, _ = solve(moments((s, u, x), y, n))
    # Score-only has no latent path. Fixed action-index basis under the same menu.
    idx = torch.eye(8, device="cuda")[None].expand(len(y), -1, -1)
    scorer, _ = solve(moments((s, idx, x), y, n))
    hs = dict(
        cpa=H,
        ordinary=atom(M[0] + M[1])[0],
        avg=atom(M.sum(0))[0],
        mgda=frob(M),
        shuffle=shuffled,
        random=atom(v)[0],
        unprotected=unprotected,
        scorer=scorer,
    )
    r.update(
        spectrum=np.linalg.svd(M, compute_uv=False).tolist(),
        payoff=payoff(M, H).tolist(),
        protection=float((b["P"].T @ b["N"] @ tt(H)).abs().max()),
        unprotected=float((b["P"].T @ b["B"] @ tt(unprotected)).abs().max()),
    )
    return {k: tt(a) for k, a in hs.items()}, r, M


@torch.no_grad()
def nonlinear(m, net, d, delta):
    out = []
    for i in range(0, len(delta), 192):
        v = batch(d, slice(i, i + 192))
        z = v["z"].clone()
        z[:, 0] += delta[i : i + 192]
        p = roll(m, z[:, :1].expand(-1, 8, -1), v["a"])
        out.append(net(z, v["im"], v["a"], p)[0] * 6)
    return torch.cat(out)


def stepkey(a, t):
    return a + "_" + str(t)


def predict(m, heads, d, b, hs, info, npairs, nat):
    n = len(d["y"])
    net = heads["base"]
    s, h, x, scale, u = derivative(m, net, d, b)
    out = {k: evaluate(v, d) for k, v in heads.items()}
    out["cache_error"] = (out["base"] - s).abs().max()
    out["base"] = s
    out["easy"] = (d["z"][:, 0] - d["z"][:, 1]).square().mean(1) <= b["threshold"]
    out["y"] = d["y"]
    for key, H in hs.items():
        xx = x @ H.T
        if key == "scorer":
            delta = xx
        else:
            dd = u if key == "unprotected" else h
            delta = (dd * xx[:, None]).sum(2)
        out["lin_" + key] = s + delta
        if key == "cpa":
            out["delta"] = delta
            extra = xx.clone()
            extra[nat:] = swap(xx[nat:])
            out["swapdelta"] = (h * extra[:, None]).sum(2)
            out["eta_bound"] = s + max(0, info["lower"]) * delta
            out["swap"] = nonlinear(m, net, d, extra @ b["N"].T)
            out["protected_error"] = ((xx @ b["N"].T) @ b["P"]).abs().max()
        for t in (0.25, 1, 3):
            if key == "scorer":
                p = s + t * delta
            else:
                p = nonlinear(
                    m, net, d, t * (xx @ b["B" if key == "unprotected" else "N"].T)
                )
            out[stepkey(key, t)] = p
            if key == "cpa":
                out["scaled_" + str(t)] = s + (p - s) / scale
                out["error_" + str(t)] = (
                    (s + (p - s) / scale - (s + t * delta)).abs().amax(1)
                )
    return {k: cpu(v) for k, v in out.items()}


def run(seed, menu):
    tag = f"{seed}_{menu}"
    mark("update" + tag)
    while not (T / "models" / f"{tag}_base.pt").exists():
        time.sleep(2)
    m = load().requires_grad_(False)
    train = combine(data(0, 0, 64, menu), data(1, 0, 128, menu))
    bas = bases(train)
    net = loadhead(tag, "base")
    H, r, G = learn(m, net, train, bas, seed)
    print("fit", tag, r["gap"], r["lower"], r["payoff"], flush=True)
    (T / "scores" / f"{tag}.json").write_text(json.dumps(r, default=float))
    np.savez(
        T / "scores" / f"{tag}.npz", **{k: cpu(v) for k, v in {**H, **bas}.items()}, M=G
    )
    while not (T / "models" / f"{tag}_prior.pt").exists():
        time.sleep(2)
    heads = {k: loadhead(tag, k) for k in methods}
    for name, a, c in [
        ("val", (64, 80), (128, 160)),
        ("cert", (80, 128), (160, 224)),
        ("test", (128, 192), (224, 288)),
    ]:
        d = combine(data(0, *a, menu), data(1, *c, menu))
        start = time.time()
        out = predict(m, heads, d, bas, H, r, (c[1] - c[0]) * 8, (a[1] - a[0]) * 16)
        np.savez_compressed(T / "scores" / f"{tag}_{name}.npz", **out)
        print(name, time.time() - start, float(out["cache_error"]), flush=True)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
