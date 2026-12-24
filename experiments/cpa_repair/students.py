"""Cross-fitted correction distillation. All decision readers stay fixed."""

from .teacher import *

methods = [
    "ordinary",
    "center",
    "rank",
    "distill",
    "unpaired",
    "paired",
    "shuffle",
    "score",
    "imitate",
    "sham",
]


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx = nn.Sequential(
            nn.Linear(202, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 96)
        )
        self.act = nn.Sequential(
            nn.Linear(242, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 96)
        )
        self.write = nn.Sequential(nn.Linear(288, 256), nn.GELU(), nn.Linear(256, 193))
        nn.init.zeros_(self.write[-1].weight)
        nn.init.zeros_(self.write[-1].bias)

    def forward(self, d, p):
        c = self.ctx(torch.cat([d["z"][:, 0], 4 * d["prev"].flatten(1)], 1))[:, None]
        a = self.act(torch.cat([p, 4 * d["a"].flatten(2)], 2))
        return self.write(torch.cat([c.expand_as(a), a, c * a], 2))


def crossdata(d):
    ds = [dict(np.load(T / f"pilot/{b}.npz")) for b in range(160)]
    return {
        **{k: v[1280:] for k, v in d.items()},
        **{
            k: torch.as_tensor(
                np.concatenate([v[k] for v in ds]), device="cuda", dtype=torch.float32
            )
            for k in ds[0]
        },
    }


def swap(v):
    return v.reshape(-1, 2, *v.shape[1:]).flip(1).flatten(0, 1)


def prepare(j, d, cross):
    folds = []
    for f in range(6):
        i = 6 * j + f
        ix = split(f)[1]
        v = subset(d, ix)
        pair = ix[ix >= 1280] - 1280
        crossv = subset(cross, pair)
        m, net = restore(T / f"out/f{i:02}_0.pt", v)
        p = m(v, torch.arange(len(ix), device="cuda"))
        pc = m(crossv, torch.arange(len(pair), device="cuda"))
        assert torch.equal(swap(crossv["a"]), v["a"][ix >= 1280])
        if f != 5:
            with np.load(T / f"out/g1024_{i:02}.npz") as z:
                assert np.array_equal(z["te"], ix.cpu().numpy())
                v["target"] = torch.tensor(z["mean_u"], device="cuda")
                assert (
                    score(net, v, p) - torch.tensor(z["base"], device="cuda")
                ).abs().amax() < 1e-4
        v["pred"] = p
        crossv["pred"] = pc
        # Auxiliary ungrounded target moves only toward a nearest feasible measured winner.
        delta = (p[:, :, None] - v["t"][:, None]).square().mean(-1)
        nearest = delta.masked_fill(~v["y"][:, None].bool(), 1e8).argmin(-1)
        q = v["t"].gather(1, nearest[:, :, None].expand_as(p))
        v["imitation"] = contrast(q - p) * v["y"].any(1)[:, None, None]
        folds.append((v, crossv, net))
    return folds


def apply(m, key, d, net):
    p = d["pred"]
    out = m(d, p)
    u = out[:, :, :192]
    if key != "ordinary":
        u = contrast(u)
    if key == "score":
        return score(net, d, p) + contrast(out[:, :, -1]), 0 * u
    return score(net, d, p + u), u


def ranking(s, y, legacy=False):
    if legacy:
        return (M - margin(s, y)).relu().square().mean()
    w = y.bool()
    mixed = w.any(1) & (~w).any(1)

    def best(mask):
        return s.masked_fill(~mask, torch.finfo(s.dtype).min).amax(1)

    gap = torch.where(mixed, best(w) - best(~w), M + 1.0)
    return (M - gap).relu().square().mean()


def fit(folds, key, seed, trace=None, legacy=False):
    torch.manual_seed(seed)
    m = Student().cuda()
    o = opt(m)
    for step in range(512):
        f = step % 5
        v, c, net = folds[f]
        N = len(v["y"]) // 3
        r = torch.randint(N, (64,), device="cuda")
        pair = torch.stack([r[32:] * 2, r[32:] * 2 + 1], 1).flatten()
        d = subset(v, torch.cat([r[:32], pair + N]))
        s, u = apply(m, key, d, net)
        err = d["pred"] + u - d["t"]
        physical = err.square().mean()
        hinge = ranking(s, d["y"], legacy)
        if key in ("ordinary", "center"):
            loss = physical
        elif key == "score":
            loss = 10 * hinge
        elif key == "rank":
            loss = 0.25 * physical + 10 * hinge
        else:
            t = d["target"]
            if key == "shuffle":
                t = t.roll(1, 1)
            elif key == "sham":
                t = -t
            elif key == "imitate":
                t = d["imitation"]
            loss = (t - u).square().mean() + 0.25 * physical + 10 * hinge
            if key in ("unpaired", "paired"):
                cr = subset(c, pair)
                _, cu = apply(m, key, cr, net)
                e = contrast(cr["pred"] + cu - cr["t"])
                a = contrast(err[32:])
                if key == "paired":
                    extra = 0.5 * (a - swap(e)).square().mean()
                else:
                    extra = 0.5 * (a.square().mean() + e.square().mean())
                loss = loss + 0.25 * extra
        if trace is not None and step % 16 == 0:
            # Keep the actual computation graph unchanged. Subtract at parameter level.
            def gradient(l):
                return torch.cat(
                    [
                        a.flatten()
                        for a in torch.autograd.grad(
                            l, tuple(m.parameters()), retain_graph=True
                        )
                    ]
                )

            g = gradient(loss)
            h = gradient(10 * hinge)
            z = g - h
            trace.append(
                torch.stack(
                    [
                        z.norm(),
                        h.norm(),
                        torch.nn.functional.cosine_similarity(z, h, dim=0),
                        g.norm(),
                        physical,
                        hinge,
                    ]
                ).detach()
            )
        update(m, o, loss)
    return m.eval()


def run(j, n):
    mark(f"student{j}")
    d = blockdata()
    data = crossdata(d)
    last = -1
    for ident in range(j, len(methods) * 3, n):
        seed = ident % 3
        key = methods[ident // 3]
        dest = T / f"out/result{seed}_{key}.npz"
        if dest.exists():
            continue
        if seed != last:
            folds = prepare(seed, d, data)
            last = seed
        start = time.time()
        m = fit(folds, key, 3072 + seed, legacy=True)
        v, c, net = folds[-1]
        with torch.no_grad():
            s, u = apply(m, key, v, net)
            cs, cu = apply(m, key, c, net)
            p = v["pred"]
            y = v["y"]
            assert torch.isfinite(s).all()
            drift = avg(u).abs().amax()
            if key != "ordinary":
                assert drift < 1e-5
            # Compare action effects for shared commands held across poses.
            er = contrast(p + u - v["t"])[256:]
            ce = contrast(c["pred"] + cu - c["t"])
            # Extra two distractors test the effect of changing the centering support.
            raw = m(v, p)[:, :, :192]
            added = avg(torch.cat([raw, raw[:, 1:3]], 1))
            dep = (added - avg(raw)).square().mean((1, 2)).sqrt()
            if key in ("score", "ordinary"):
                dep = dep * 0
            stats = dict(
                s=s,
                u_norm=norm(u),
                y=y,
                base=score(net, v, p),
                h=v["h"],
                drift=drift,
                cs=cs,
                cy=c["y"],
                dependence=dep,
                effect=(er - swap(ce)).square().mean((1, 2)),
                pred_err=(p + u - v["t"]).square().mean((1, 2)),
                before=(p - v["t"]).square().mean((1, 2)),
            )
            torch.save(m.state_dict(), T / f"out/student{seed}_{key}.pt")
            save(dest, **stats)
            print(seed, key, time.time() - start, win(s, y)[:256].mean().item())


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
