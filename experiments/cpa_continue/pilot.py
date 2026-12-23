"""Replay from deterministic start for each branch, including contact solver history."""

from experiments.cpa_escape.collect import *
from experiments.cpa_escape.cache import own

out = R / "continuation"
cols = [0, 1, 2, 3, 4, 8, 10, 14]


@torch.inference_mode()
def run(j, n, start, end):
    receipt(f"cont_pilot{j}")
    (D / f"cont_pilot{j}.json").replace(out / f"pilot{j}.json")
    models = actors()
    f, idx = source()
    sims = [[PushT() for _ in range(128)], [env() for _ in range(256)]]
    e = env()
    jobs = [(k, b) for b in range(start, end) for k in [0, 1] if k or b < end // 2]
    for k, b in jobs[j::n]:
        now = time.time()
        path = out / f"pilot/{k}_{b:03d}.npz"
        if path.exists():
            continue
        d = dict(np.load(T / "blocks" / path.name))
        x, g, rgb, prev = paired(e, d["ids"]) if k else native(f, d["ids"])
        np.testing.assert_allclose(x, d["x"])
        plans = d["a"][:, cols + ([i + 15 for i in cols] if k else [])]
        A = plans.reshape(-1, 25, 2)
        w = plans.shape[1]

        def restore():
            for l, sim in enumerate(sims[k]):
                (reset if k else setup)(sim, x[l // w], g[l // w])
            hits, st = zip(*(play(sim, u) for sim, u in zip(sims[k], A)))
            return np.array(hits), np.array(st)

        h1, st = restore()
        pics = np.stack([sim.render() for sim in sims[k]])
        later = []
        commands = []
        for pos, ix in enumerate([0, 2, 3, 5, 7]):
            m = models[ix]
            if pos:
                htmp, ss = restore()
                assert np.array_equal(h1, htmp) and np.array_equal(ss, st)
            z = code(m, pics)
            goal = code(m, rgb[:, 1]).repeat_interleave(w, 0)
            u = plan(m, z, goal, A[:, -5:])
            later.append([play(sim, v)[0] for sim, v in zip(sims[k], u)])
            commands.append(u)
        h = np.stack([h1, *later], 1).reshape(16, w, -1)
        ref = d["hit"][:, cols + ([i + 15 for i in cols] if k else [])]
        assert np.array_equal(h[:, :, 0], ref[:, :, 0])
        mm = ((h[:, :, :2] > 0).any(2) != (ref > 0).any(2)).sum()
        with path.with_suffix(".part").open("wb") as buf:
            np.savez_compressed(
                buf,
                h=h,
                ref=ref,
                st=st,
                commands=commands,
                elapsed=time.time() - now,
                ids=d["ids"],
            )
        path.with_suffix(".part").replace(path)
        print(j, path.name, round(time.time() - now, 2), mm)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
