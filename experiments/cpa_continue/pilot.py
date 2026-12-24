"""Replay from deterministic start for each branch, including contact solver history."""

from experiments.cpa_escape.collect import *
from experiments.cpa_escape.cache import own

out = R / "continuation"
cols = [0, 1, 2, 3, 4, 8, 10, 14]


@torch.inference_mode()
def run(j, n, start, end, feedback=False):
    label = "refresh" if feedback else "pilot"
    (out / label).mkdir(exist_ok=True)
    receipt(f"cont_{label}{j}")
    (D / f"cont_{label}{j}.json").replace(out / f"{label}{j}.json")
    models = [load()] if feedback else actors()
    f, idx = source()
    sims = [[PushT() for _ in range(128)], [env() for _ in range(256)]]
    e = env()
    jobs = [(k, b) for b in range(start, end) for k in [0, 1] if k or b < end // 2]
    for k, b in jobs[j::n]:
        now = time.time()
        path = out / f"{label}/{k}_{b:03d}.npz"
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
            m = models[0 if feedback else ix]
            if pos:
                htmp, ss = restore()
                assert np.array_equal(h1, htmp) and np.array_equal(ss, st)
            z = code(m, pics)
            goal = code(m, rgb[:, 1]).repeat_interleave(w, 0)
            parts = (
                [[25], [15, 10], [10, 10, 5], [5, 20], [5] * 5][pos]
                if feedback
                else [25]
            )
            last = A[:, -5:]
            hits = np.zeros(len(A), dtype=int)
            chunks = []
            for length in parts:
                if chunks:
                    z = code(m, np.stack([sim.render() for sim in sims[k]]))
                u = plan(m, z, goal, last)[:, :length]
                h = np.array([play(sim, v)[0] for sim, v in zip(sims[k], u)])
                hits = np.where(
                    (hits == 0) & (h > 0), h + sum(c.shape[1] for c in chunks), hits
                )
                last = u[:, -5:]
                chunks.append(u)
            later.append(hits)
            commands.append(np.concatenate(chunks, 1))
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
