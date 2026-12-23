"""Predefined nuisance and proposal controls. No weight or deployment changes."""

from .cache import *
from .fit import Net, table


@torch.no_grad()
def run(g):
    device(f"probe{g}")
    m = load()
    models = {}
    for arm in ["mse", "cpa", "frozen", "setloss", "rank", "action", "conditional"]:
        for s in (3072, 3073, 3074):
            net = Net(arm).cuda().eval()
            net.load_state_dict(
                torch.load(T / "models" / f"{s}_{arm}.pt", weights_only=True)
            )
            models[f"{arm}_{s}"] = net
    rows = []
    data = table(T / "pair1.npz")
    es = [env() for j in range(128)]
    for base in range(128 * g, 128 * g + 128, 4):
        files = [np.load(T / "roots" / f"{i+99000}.npz") for i in range(base, base + 4)]
        v = lambda k: np.stack([f[k] for f in files])
        z, im, a, p, y = [
            data[k][512 + base * 2 : 520 + base * 2]
            for k in ["z", "im", "a", "pred", "y"]
        ]
        rgb = v("rgb")[:, [0, 2, 1, 2]].reshape(8, 2, 224, 224, 3)
        rgb = np.clip(0.88 * rgb + 18, 0, 255).astype(np.uint8)
        zn = code(m, rgb.reshape(-1, 224, 224, 3)).reshape(8, 2, 192)
        pn = predict(m, zn.cpu().numpy(), a.cpu().numpy())
        rec = {}
        # Independent plan donor. Same 16 transforms, no commands chosen for this recipient.
        b = np.stack(
            [
                np.load(T / "roots" / f"{97000+i}.npz")["a"]
                for i in range(base, base + 4)
            ]
        ).repeat(2, 0)
        x = v("x").reshape(8, -1)
        goal = v("g").repeat(2, 0)
        for j, e in enumerate(es):
            reset(e, x[j // 16], goal[j // 16])
        u = b.reshape(-1, 25, 2)
        h, st = zip(*(play(e, w) for e, w in zip(es, u)))
        t = code(m, np.stack([e.render() for e in es]))
        u2 = plan(m, t, z[:, 1].repeat_interleave(16, 0), u[:, -5:])
        h2, _ = zip(*(play(e, w) for e, w in zip(es, u2)))
        rec["unguided"] = (np.array(h) + np.array(h2) > 0).reshape(8, 16)
        bp = predict(m, z.cpu().numpy(), b)
        for variant, args in [
            ("light", (zn, im.new_tensor(thumb(rgb)), a, p.new_tensor(pn))),
            ("unguided", (z, im, a.new_tensor(b), p.new_tensor(bp))),
            ("swap", (z, im.reshape(4, 2, 2, 768).flip(1).reshape_as(im), a, p)),
        ]:
            for tag, net in models.items():
                rec[variant + tag] = net(*args)[0].cpu().numpy()
        rows.append(rec)
        if base % 32 == 0:
            print(base, flush=True)
    np.savez_compressed(
        T / f"probe{g}.npz",
        **{k: np.concatenate([d[k] for d in rows]) for k in rows[0]},
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
