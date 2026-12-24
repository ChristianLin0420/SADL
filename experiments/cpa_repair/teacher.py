"""Search the measured row span with exact projection, then check nonlinear choices."""

from .common import *

M = 0.01


def proj(v, fix=False):
    if not fix:
        return contrast(v)
    return torch.cat([v[:, :1] * 0, contrast(v[:, 1:])], 1)


def norm(v):
    return v.flatten(1).norm(dim=1)


def margin(s, y):
    return s.masked_fill(~y.bool(), -2.0).amax(1) - s.masked_fill(y.bool(), -2.0).amax(
        1
    )


def win(s, y):
    return y.gather(1, s.argmax(1, keepdim=True)).flatten()


def expand(net, d, p, fix=False, relax=False, steps=48):
    y = d["y"]
    raw = d["t"] - p
    target = proj(raw, fix)
    radius = norm(target)
    # The residual matrix may be rank deficient. Use its actual row space.
    _, s, V = torch.linalg.svd(raw, full_matrices=False)
    V = V * (s > 1.0e-5 * s[:, :1])[:, :, None]
    base = score(net, d, p)
    orig = win(base, y)
    mixed = y.max(1).values > y.min(1).values
    best = target.clone()
    cost = torch.full_like(orig, torch.inf)
    teacher = score(net, d, p + target)

    def consider(u, sc):
        nonlocal best, cost
        good = (margin(sc, y) >= M) & mixed
        dist = norm(u - target)
        use = good & (dist < cost)
        cost = torch.where(use, dist, cost)
        best = torch.where(use[:, None, None], u, best)

    scalar = []
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        sc = score(net, d, p + t * target)
        consider(t * target, sc)
        scalar.append(win(sc, y))
    # Optimize in a K by K basis. Project back into the ball centered on target.
    v = torch.zeros_like(raw)
    for it in range(steps):
        u = (target + v).detach().requires_grad_()
        sc = score(net, d, p + u)
        m = margin(sc, y)
        consider(u.detach(), sc.detach())
        grad = torch.autograd.grad(m.sum(), u)[0]
        grad = proj((grad @ V.transpose(1, 2)) @ V, fix)
        length = norm(grad).clamp_min(1.0e-10)
        active = (m.detach() < M) & mixed
        step = ((M * 1.2 - m.detach()) / length).clamp_min(0).minimum(radius * 0.20)
        v = v + grad * (step / length)[:, None, None]
        v = torch.where(active[:, None, None], v, v * 0.92)
        if not relax:
            v = v * (radius / norm(v).clamp_min(1.0e-12)).clamp_max(1)[:, None, None]
    valid = torch.isfinite(cost)
    fallback = torch.where(
        ((orig == 1) & mixed)[:, None, None], torch.zeros_like(target), target
    )
    u = torch.where(valid[:, None, None], best, fallback)
    ts = score(net, d, p + u)
    err = norm(u - raw).square() - norm(raw).square()
    drift = avg(u).abs().flatten(1).amax(1)
    assert torch.isfinite(u).all() and (drift < 2e-5).all()
    assert (margin(ts, y)[valid] >= M - 1e-5).all()
    if fix:
        assert u[:, 0].abs().max() < 1e-5
    if not relax:
        assert (err <= 0.001 + 0.00001 * norm(raw).square()).all()
    return dict(
        u=u,
        valid=valid,
        s=ts,
        m=margin(ts, y),
        win=win(ts, y),
        dist=err,
        drift=drift,
        oracle=torch.stack(scalar).amax(0),
        end=win(teacher, y),
    )


def run(j, n, limit):
    mark(f"teacher{limit}_{j}")
    data = blockdata()
    for i in range(j, 18, n):
        if i % 6 == 5:
            continue
        path = T / f"out/g{limit}_{i:02}.npz"
        if path.exists():
            continue
        te = split(i % 6)[1]
        te = te[(te < limit) | ((te >= 1280) & (te < 1280 + 2 * limit))]
        d = subset(data, te)
        m, net = restore(T / f"out/f{i:02}_0.pt", d)
        p = m(d, torch.arange(len(te), device="cuda"))
        base = score(net, d, p)
        y = d["y"]
        output = dict(
            te=te,
            y=y,
            base=base,
            ref=y[:, 0],
            orig=win(base, y),
            full=win(score(net, d, d["t"]), y),
            sensitive=win(score(net, d, p + proj(d["t"] - p)), y),
        )
        for name, fix, relax in [
            ("mean", False, False),
            ("protect", True, False),
            ("relaxed", False, True),
        ]:
            result = expand(net, d, p, fix, relax)
            for k, v in result.items():
                if k != "u" or (name == "mean" and limit == 1024):
                    output[name + "_" + k] = v
        save(path, **output)
        print(i, len(te), float((output["mean_win"] - output["orig"]).mean()))


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
