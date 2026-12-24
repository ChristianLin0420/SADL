"""Frozen encoder, supervised residual transition, followed by fresh policy readers."""

from .screen import *


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(444, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 256),
            nn.GELU(),
            nn.Linear(256, 192),
        )

    def forward(self, d, ix):
        a = d["a"][ix]
        p = d["p"][ix]
        ctx = torch.cat([d["z"][ix, 0], 4 * d["prev"][ix].flatten(1)], 1)
        return p + self.net(
            torch.cat([ctx[:, None].expand(-1, p.size(1), -1), p, 4 * a.flatten(2)], 2)
        )


def sample(tr):
    r = tr[torch.randint(len(tr), (64,), device="cuda")]
    q = 1280 + 2 * r[32:]
    return torch.cat([r[:32], q, q + 1])


def opt(m):
    return torch.optim.AdamW(m.parameters(), lr=0.001, fused=True)


def update(m, o, l):
    o.zero_grad(set_to_none=True)
    l.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
    o.step()


def run(j, n):
    mark(f"trans{j}")
    d = blockdata()
    for i in range(j, 18, n):
        fold = i % 6
        seed = 3072 + i // 6
        tr, te = split(fold)
        path = T / f"out/t{i:02d}.npz"
        if path.exists():
            continue
        t0 = time.time()
        truth = d["t"]
        out = dict(te=te, y=d["y"][te], h=d["h"][te])
        centered = lambda v: v - v.mean(1, keepdim=True)
        for key in ["frozen", "mse", "effects", "shuffle"]:
            torch.manual_seed(seed)
            model = Model().cuda()
            o = opt(model)
            if key == "frozen":
                pred = d["p"]
            else:
                for step in range(512):
                    ix = sample(tr)
                    q = model(d, ix)
                    v = truth[ix]
                    if key == "shuffle":
                        v = v.roll(1, 1)
                    err = q - v
                    loss = (
                        err.square().mean()
                        if key == "mse"
                        else centered(err).square().mean()
                        + 0.1 * err.mean(1).square().mean()
                    )
                    update(model, o, loss)
                with torch.no_grad():
                    pred = torch.cat(
                        [
                            model(d, u)
                            for u in torch.arange(len(d["y"]), device="cuda").split(128)
                        ]
                    )
            a = pred[te]
            b = truth[te]
            out[key + "_stats"] = torch.stack(
                [
                    (a - b).square().mean((1, 2)),
                    centered(a - b).square().mean((1, 2)),
                    torch.nn.functional.cosine_similarity(
                        centered(a).flatten(1), centered(b).flatten(1)
                    ),
                ],
                1,
            )
            out[key + "_dist"] = -(a - d["z"][te, 1:]).square().mean(2)
            args = inputs({**d, "p": pred}, "base")
            for objective in ["raw", "factor"]:
                torch.manual_seed(seed)
                net = Net(args).cuda()
                o = opt(net)
                for it in range(256):
                    ix = sample(tr)
                    s, h = net([x[ix] for x in args]).unbind(-1)
                    e = d["h"][ix]
                    y = d["y"][ix]
                    if objective == "raw":
                        loss = (s - y).square().mean() + 0.2 * (h - e).square().mean()
                    else:
                        loss = (
                            (1 - e) * (s.sigmoid() - y).square()
                            + (h.sigmoid() - e).square()
                        ).mean()
                    update(net, o, loss)
                with torch.no_grad():
                    s, h = net([x[te] for x in args]).unbind(-1)
                    out[key + "_" + objective] = (
                        s
                        if objective == "raw"
                        else h.sigmoid() + (1 - h.sigmoid()) * s.sigmoid()
                    )
                if fold == 5 and key in ["mse", "effects"]:
                    torch.save(
                        (model.state_dict(), net.state_dict()),
                        T / f"out/transition_{key}_{objective}_{seed}.pt",
                    )
        assert all(x.isfinite().all() for x in out.values())
        np.savez_compressed(path, **{k: x.cpu().numpy() for k, x in out.items()})
        print(i, time.time() - t0)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
