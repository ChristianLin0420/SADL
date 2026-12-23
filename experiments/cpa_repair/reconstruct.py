"""Replicate the archived two transition objectives, then balance domain sampling."""

from .common import *
import itertools


def sample(tr, balanced):
    a = 48 if balanced else 32
    b = 24 if balanced else 32
    r = tr[torch.randint(len(tr), (a + b,), device="cuda")]
    pair = 1280 + 2 * r[a:]
    return torch.cat([r[:a], pair, pair + 1])


def run(j, n):
    mark(f"recon{j}")
    d = blockdata()
    for ident in range(j, 36, n):
        i = ident % 18
        bal = ident // 18
        seed = 3072 + i // 6
        fold = i % 6
        tr, te = split(fold)
        test = subset(d, te)
        dest = T / f"out/f{ident:02}.npz"
        if dest.exists():
            continue
        out = dict(y=test["y"], h=test["h"], te=te)
        preds = []
        nets = []
        start = time.time()
        for a in range(2):
            torch.manual_seed(seed)
            model = Model().cuda()
            o = opt(model)
            for step in range(512):
                ix = sample(tr, bal)
                err = model(d, ix) - d["t"][ix]
                loss = (
                    contrast(err).square().mean() + 0.1 * avg(err).square().mean()
                    if a
                    else err.square().mean()
                )
                update(model, o, loss)
            with torch.no_grad():
                p = torch.cat(
                    [
                        model(d, u)
                        for u in torch.arange(len(d["y"]), device="cuda").split(128)
                    ]
                )
            args = inputs({**d, "p": p}, "base")
            torch.manual_seed(seed)
            net = Net(args).cuda()
            o = opt(net)
            for step in range(256):
                ix = sample(tr, bal)
                s, h = net([v[ix] for v in args]).unbind(-1)
                e = d["h"][ix]
                y = d["y"][ix]
                update(
                    net,
                    o,
                    (
                        (1 - e) * (s.sigmoid() - y).square()
                        + (h.sigmoid() - e).square()
                    ).mean(),
                )
            torch.save(
                (model.state_dict(), net.state_dict()), T / f"out/f{ident:02}_{a}.pt"
            )
            preds.append(p[te])
            nets.append(net.eval())
            err = p[te] - test["t"]
            out[f"err{a}"] = torch.stack(
                [avg(err).square().mean((1, 2)), contrast(err).square().mean((1, 2))], 1
            )
        with torch.no_grad():
            for u, v, r in itertools.product(range(2), repeat=3):
                p = avg(preds[u]) + contrast(preds[v]) if u != v else preds[u]
                out[f"s{u}{v}{r}"] = score(nets[r], test, p)
            if not bal:
                old = np.load(R / f"continuation/out/t{i:02}.npz")
                assert np.array_equal(old["te"], te.cpu().numpy())
                for a, key in enumerate(["mse", "effects"]):
                    new = out["s" + str(a) * 3].cpu().numpy()
                    ref = old[key + "_factor"]
                    out[f"mismatch{a}"] = (new.argmax(1) != ref.argmax(1)).sum()
                    out[f"drift{a}"] = abs(new - ref).max()
        assert all(torch.isfinite(x).all() for x in out.values() if torch.is_tensor(x))
        save(dest, **out)
        print(ident, round(time.time() - start, 2))


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
