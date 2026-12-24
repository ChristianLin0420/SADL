from .exposure import *
import shutil


def prepare():
    rows = []
    for i in range(95000, 95512):
        f = np.load(D / f"fit_{i}.npz")
        h = f["hit"].any(-1)
        a = (f["actions"] - mean) / std
        conflict = bool(h.any(1).all() and not h.all(0).any())
        cost = ((a[None] - a[:2, None]) ** 2).mean((2, 3))
        j = np.where(h, cost, np.inf).argmin(1)
        j = np.where(h.any(1), j, np.arange(2))
        pair = np.stack([j, (j + 8) % 16], 1)
        first = f["first"].reshape(2, 16, -1)[np.arange(2)[:, None], pair]
        s = f["x"]
        y = np.c_[(s[:, 2:4] - 256) / 50, np.sin(s[:, 4]), np.cos(s[:, 4])]
        rows.append(
            (
                np.load(R / f"frames_fit_{i}.npz")["x"],
                conflict,
                a[j],
                a[pair],
                first,
                f["embedding"],
                y,
                j,
            )
        )
    np.savez(
        R / "arrays.npz",
        **dict(
            zip(
                "rgb mask label pair first emb state j".split(),
                map(np.stack, zip(*rows)),
            )
        ),
    )


def mag(loss, parameters):
    grads = torch.autograd.grad(
        loss, list(parameters), allow_unused=True, retain_graph=True
    )
    return float(sum(g.square().sum() for g in grads if g is not None).sqrt())


def run(seed, arm):
    tag = f"adapt{seed}_{arm}"
    receipt(tag)
    model = load(seed)
    data, train, t, X = setup()
    f = np.load(R / "arrays.npz")
    rgb = f["rgb"]
    keep = np.flatnonzero(f["mask"])
    print(tag, len(keep), rgb.shape, flush=True)
    torch.manual_seed(seed)
    head = torch.nn.Linear(192, 4).cuda()
    opt = torch.optim.AdamW(
        [*model.parameters(), *head.parameters()], lr=3e-6, weight_decay=0.001
    )
    reg = regularizer()
    logs = []
    start = time.time()
    for i in range(64):
        torch.manual_seed(seed * 10000 + i)
        idx = np.random.default_rng(910000 * seed + i).choice(1024, 32, replace=False)
        model.train()
        opt.zero_grad(set_to_none=True)
        main, m = base(model, train, t, idx, reg)
        if arm == "bc":
            z = code(model, X[idx, 1].copy())
            g = code(model, X[idx, 6].copy()).detach()
            main = (command(model, z, g, t[idx, 0]) - t[idx, 1]).square().mean()
        model.eval()
        rows = np.random.default_rng(32000 + i).choice(
            512 if arm == "success" else keep, 16, replace=False
        )

        def val(k):
            return torch.tensor(f[k][rows], device="cuda", dtype=torch.float32)

        fixed = (
            [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not n.startswith("intent_actor.net.")
            ]
            if arm == "actor"
            else []
        )
        for p in fixed:
            p.requires_grad_(False)
        z = code(model, rgb[rows].reshape(-1, *rgb.shape[2:])).reshape(16, 3, 192)
        x = z[:, :2].reshape(32, 192)
        g = z[:, 2:].detach().expand(-1, 2, -1).reshape(32, 192)
        prev = torch.tensor(np.tile(-mean / std, 5), device="cuda").expand(32, 10)
        u = command(model, x, g, prev).view(16, 2, 10)
        target = val("label").view_as(u)
        diff = lambda a: a[:, 1] - a[:, 0]
        d = u - target
        l = d.square().mean()
        delta = diff(target)
        if arm == "shuffle":
            delta = delta.roll(1, 0)
        c = (diff(u) - delta).square().mean()
        mid = d.mean(1).square().mean()
        torch.testing.assert_close(mid + diff(d).square().mean() / 4, l)
        extra = 0.5 * l + 0.25 * c
        if arm in ["success", "weighted"]:
            extra = l
        elif arm == "balanced":
            extra = mid + 0.25 * c
        elif arm == "state":
            extra = (head(x) - val("state").view(32, 4)).square().mean()
        elif arm == "replay":
            extra = (z - val("emb")).square().mean()
        elif arm == "fork":
            preds = model.predict(
                x.repeat_interleave(2, 0)[:, None],
                model.action_encoder(val("pair").reshape(64, 1, 10)),
            )[:, 0]
            err = (preds - val("first").view_as(preds)).view(32, 2, 192)
            extra = err.square().mean() + 0.25 * diff(err).square().mean()
        elif arm in ["continue", "bc"]:
            extra = l.detach() * 0
        for p in fixed:
            p.requires_grad_(True)
        ge = ga = 0.0
        if arm == "cpa" and i in [0, 31, 63]:
            ge = mag(c, model.encoder.parameters())
            ga = mag(c, model.intent_actor.net.parameters())
        (main + 0.1 * extra).backward()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        logs.append(
            [
                *m.cpu().tolist(),
                float(grad),
                l.item(),
                c.item(),
                mid.item(),
                extra.item(),
                ge,
                ga,
                time.time() - start,
            ]
        )
        if i % 16 == 0:
            print(tag, i, logs[-1], flush=True)
    out = R / "hf" / tag
    out.mkdir(exist_ok=True)
    for fname in ["config.json", "action_stats.json"]:
        shutil.copy(A / fname, out / fname)
    torch.save(model.state_dict(), out / "weights_epoch_1.pt")
    np.save(D / f"{tag}.npy", np.array(logs))
    probe(model, data, X, tag)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        prepare()
    else:
        run(int(sys.argv[1]), sys.argv[2])
