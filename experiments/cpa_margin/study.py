"""Pooled decision head, then finite checked adaptation of the image projection only."""

import math, time
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from .frozen import *
from .audit import T
from mh_peira_svreg.margin import project, common, costs, risks

MODES = ["absolute", "ordinary", "direct", "sum", "free", "CPA", "latent"]


def inputs(a, context):
    return torch.cat(
        [T(commands(a)), T(context).reshape(len(a), 1, -1).expand(-1, 32, -1)], -1
    )


def features(z, x):
    t = torch.cat([z[:, 2], z[:, 3] - z[:, 2], z[:, 2] - z[:, 1]], 1)
    return torch.cat([x, t[:, None].expand(-1, 32, -1)], -1)


def paired(z):
    return torch.stack([z[:, :2]] * 3 + [z[:, 2:3].expand(-1, 2, -1)], 2).flatten(0, 1)


def success(o):
    p = o.sigmoid()
    return (1 - p[..., 4]) * p[..., 0] + p[..., 4] * p[..., 2]


def pool(seed, x, y):
    torch.manual_seed(seed)
    x = x.flatten(0, 1)
    y = y.flatten(0, 1)
    mu = x.mean(0)
    sd = x.std(0).clamp_min(1e-5)
    x = ((x - mu) / sd).clamp(-6, 6)
    net = nn.Sequential(
        nn.Linear(x.size(-1), 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, 5),
    ).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    gen = torch.Generator(device="cuda").manual_seed(seed + 115)
    for _ in range(16):
        for ids in torch.randperm(len(x), device="cuda", generator=gen).split(512):
            o = net(x[ids])
            g = y[ids, 2:]
            loss = bce((1 - g) * o[:, :2] + g * o[:, 2:4], y[ids, :2]) + bce(
                o[:, 4:], g
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval().requires_grad_(False), mu, sd


def rowrisk(s, y):
    gap = s.masked_fill(y.bool(), -torch.inf).amax(-1) - s.masked_fill(
        ~y.bool(), -torch.inf
    ).amax(-1)
    ok = y.amax(-1) != y.amin(-1)
    return (
        torch.nn.functional.softplus(gap.masked_fill(~ok, -torch.inf) / 0.05)
        / math.log(2)
    ).mean()


def descend(loss, mode):
    v = torch.zeros((192, 192), device="cuda")
    hist = []
    step = 0.2
    for it in range(64):
        v.requires_grad_()
        l = loss(v)
        gs = [
            project(
                torch.autograd.grad(q, v, retain_graph=True)[0],
                0 if mode == "free" else 16,
            )
            for q in l.unbind()
        ]
        g, t = common(*gs) if len(gs) == 2 else (gs[0], v.new_tensor(1.0))
        norm = g.norm().item()
        if not math.isfinite(norm):
            raise ArithmeticError(mode)
        if norm < 1.0e-8:
            break
        with torch.no_grad():
            step = min(step * 1.5, 0.2)
            for back in range(16):
                trial = v - (step / norm) * g
                after = loss(trial)
                if (after <= l - 0.05 * step * norm).all() and (after < l).all():
                    break
                step /= 2
            else:
                break
            hist.append(
                dict(
                    before=l.tolist(),
                    after=after.tolist(),
                    norm=norm,
                    step=step,
                    mixture=t.item(),
                    halvings=back,
                )
            )
            v = trial
    if mode != "free":
        assert (v[:, :16] == 0).all()
    return v.detach(), hist


def run(seed, keys):
    init(seed, "study" + keys[0])
    fitdata = dict(np.load(fit.D / "fit.npz"))
    val = dict(np.load(R / "val.npz"))
    ds = [panel(k) for k in PANELS]
    a = np.concatenate([d["actions"] for d in ds])
    xm = inputs(a, np.zeros((512, 10, 2))).repeat_interleave(2, 0)
    xn = inputs(fitdata["actions"][:576], fitdata["context"][:576])
    xt = inputs(val["actions"][:, :32], val["context"])
    xf = torch.cat([xm[:512], xn])
    y = torch.cat(
        [T(ds[0]["labels"]).flatten(0, 1), T(fitdata["labels"][:576])[:, :, [0, 2, 3]]]
    )
    c = costs(y[:512, :, 0].reshape(-1, 2, 32))
    for key in keys:
        start = time.time()
        path = CACHE / f"{seed}_{key}.npz"
        assert digest(path) == read(OUT / f"{seed}_{key}_check.json")["sha"]
        b = np.load(path)
        dm = T(np.load(CACHE / f"{seed}_{key}_damped.npy"))

        def join(b, d):
            z, n = T(b["z"]), T(b["n"])
            return torch.cat(
                [paired(z), paired(z[256:, [3, 4, 2]]), paired(d), n[:576], n[768:]]
            )

        z = join(b, dm[0])
        train = lambda t: torch.cat([t[:512], t[2048:2624]])

        def standard(x):
            w = train(x)
            return (x - w.mean((0, 1))) / w.std((0, 1)).clamp_min(0.01)

        cls = (
            standard(join(np.load(CACHE / f"{seed}_cls.npz"), dm[1]))
            if key == "B"
            else None
        )
        scale = train(z).std((0, 1)).clamp_min(0.01)
        net, mu, sd = pool(seed, features(train(z), xf), y)

        def predict(z, x):
            return success(net(((features(z, x) - mu) / sd).clamp(-6, 6)))

        def objective(v):
            r = predict(z0 + (h0 @ v) * scale, xf)
            err = r - y[..., 0]
            anchor = err.square().mean()
            if mode == "absolute":
                return anchor[None]
            anchor = anchor + (err - err.mean(1, keepdim=True)).square().mean()
            if mode == "ordinary":
                return anchor[None]
            if mode == "direct":
                return (anchor + 0.1 * rowrisk(r[:512], y[:512, :, 0]))[None]
            q = risks(r[:512].reshape(-1, 2, 32), c, 0.05).mean(0)
            if mode == "sum":
                q = q.sum()[None]
            return anchor + 0.1 * q

        saved = dict(model=net.state_dict(), mu=mu, sd=sd, scale=scale)
        for mode in [key] + (MODES if key == "B" else []):
            t = time.time()
            h = standard(z) if mode == "latent" else cls
            if mode == key:
                zz = z
                hist = []
            else:
                z0, h0 = train(z), train(h)
                v, hist = descend(objective, mode)
                saved[mode] = v
                zz = z + (h @ v) * scale
            with torch.no_grad():
                score = predict(zz, torch.cat([xm, xm[512:], xm[512:], xn, xt]))
                assert score.shape == (2752, 32) and score.isfinite().all()
                out = dict(
                    natural=score[2624:],
                    matched=score[512:1024],
                    tint=score[1024:1536],
                    damped=score[1536:2048],
                    source=zz[:1024, 2],
                )
                file = OUT / f"{seed}_{mode}_scores.npz"
                np.savez_compressed(
                    file, **{k: v.cpu().numpy() for k, v in out.items()}
                )
                info = dict(
                    sha=digest(file),
                    updates=hist,
                    seconds=time.time() - t,
                    drift=(zz - z)[..., :16].abs().max().item(),
                    peak=torch.cuda.max_memory_allocated(),
                    total=time.time() - start,
                )
                write(OUT / f"{seed}_{mode}_fit.json", info)
                print(seed, mode, len(hist), info["drift"], info["total"])
        torch.save(saved, CACHE / f"{seed}_{key}_model.pt")


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2:])
