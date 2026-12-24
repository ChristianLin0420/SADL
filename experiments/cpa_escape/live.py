"""Reconstruct actions online from new HDF5 histories. No outcome tables or cached actions."""

from .update import *


@torch.inference_mode()
def run(worker):
    mark(f"live{worker}")
    models = actors()
    m = models[0]
    f, ids = source()
    cfg = json.loads((T / "selection.json").read_text())
    policies = []
    for k in [0, 1]:
        for seed in [3072, 3073, 3074]:
            tag = f"{seed}_{k}"
            for key in ["primary", "best"]:
                use = cfg[str(k)][key]
                head = loadhead(tag, "base" if "_" in use else use)
                pars = {
                    j: tt(v) for j, v in np.load(T / "scores" / f"{tag}.npz").items()
                }
                policies.append((k, seed, key, use, head, pars))
    es = [PushT() for _ in range(16 * 13)]
    data = []
    for j in range(2048 + 16 * worker, 3072, 64):
        x, g, rgb, prev = native(f, ids[j : j + 16])
        act = []
        for model in models:
            h = code(model, rgb.reshape(-1, 224, 224, 3)).reshape(16, 2, 192)
            if not act:
                z = h
            act.append(plan(model, h[:, 0], h[:, 1], prev))
        im = tt(thumb(rgb))
        aa = tt(np.concatenate([alternatives(act[0]), np.stack(act[1:], 1)], axis=1))
        choices = [np.zeros(16, dtype=int)]
        for k, seed, key, use, head, b in policies:
            index = np.r_[0, 8:15] if k else np.arange(8)
            a = aa[:, index]
            zz = z.clone()
            add = 0
            if "_" in use:
                arm, step = use.rsplit("_", 1)
                dx = float(step) * (
                    F.normalize((im[:, 0] - b["c"]) @ b["L"], dim=-1) @ b[arm].T
                )
                if arm == "scorer":
                    add = dx
                else:
                    zz[:, 0] += dx @ b["N"].T
            p = roll(m, zz[:, :1].expand(-1, 8, -1), a)
            score = 6 * head(zz, im, a, p)[0] + add
            choices.append(index[cpu(score.argmax(1))])
        ix = np.stack(choices, 1)
        # Reuse a trajectory only for literally identical start + plan choices
        rows, inv = np.unique(
            (np.arange(16)[:, None] * 15 + ix).flatten(), return_inverse=True
        )
        u = cpu(aa.flatten(0, 1))[rows]
        sims = es[: len(u)]
        for b, i in zip(sims, rows // 15):
            setup(b, x[i], g[i])
        h1, _ = zip(*(play(b, v) for b, v in zip(sims, u)))
        end = code(m, np.stack([b.render() for b in sims]))
        nxt = plan(m, end, z[rows // 15, 1], u[:, -5:])
        h2, _ = zip(*(play(b, v) for b, v in zip(sims, nxt)))
        hits = (np.array(h1) + np.array(h2) > 0)[inv].reshape(16, 13)
        data.append((ix, hits))
        print(j, len(u), flush=True)
    np.savez_compressed(
        T / f"live{worker}.npz",
        ix=np.concatenate([r[0] for r in data]),
        hit=np.concatenate([r[1] for r in data]),
        ixblock=np.arange(worker, 64, 4),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
