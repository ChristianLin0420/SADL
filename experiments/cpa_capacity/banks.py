"""Fresh development only. Unconditional sets followed by separate conflict sampling."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pathlib import Path
from experiments.cpa_interaction import scenes
from experiments.cpa_decision import tasks
from experiments.cpa_interaction.background import COLOR, ALT

D = Path("runs/capacity")
O = Path("docs/mh_peira/conditional/capacity")


def sample(job):
    i, axis, dam = job
    env = tasks.env
    env.damping = dam
    color = env.variation_space["background"]["color"]
    color.value[:] = COLOR
    x, g, a, rgb, y, st, goal, h, alt, cmd = scenes.group((i, axis))
    assert np.array_equal(x, alt)
    assert abs(env.space.damping - (dam or 0)) < 1e-8
    tgt = tasks.visible(g)
    dist = tasks.distances(rgb, tgt)
    weak = (dist[..., 0] < 20) & (dist[..., 1] < np.pi / 9)

    # Same criterion as simulator, verified against every native label.
    def evaluate(y, goal):
        return (np.linalg.norm(y[..., :4] - goal[:4], axis=-1) < 20) & (
            abs(np.angle(np.exp(1j * (y[..., 4] - goal[4])))) < np.pi / 9
        )

    np.testing.assert_array_equal(evaluate(y, goal), y[..., 8])
    return dict(
        id=i,
        axis=axis,
        x=x,
        aim=g,
        actions=a,
        weak=weak,
        rgb=rgb,
        y=y,
        goal=goal,
        states=st,
        hashes=h,
    )


def save(tag, rows):
    d = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    assert len(np.unique(d["hashes"])) == 2 * len(rows)
    np.savez_compressed(D / f"{tag}.npz", **d)
    np.savez_compressed(
        O / f"{tag}_truth.npz",
        **{k: v for k, v in d.items() if k not in ("x", "aim", "rgb")},
    )
    print(tag, len(rows), d["y"][..., 8].mean(), flush=True)


def main():
    with ProcessPoolExecutor(
        8, mp_context=mp.get_context("spawn"), initializer=scenes.init
    ) as pool:

        def jobs(base, n, dam=None):
            return [
                (base + i, "rotation" if i % 2 == 0 else "translation", dam)
                for i in range(n)
            ]

        def fetch(j):
            return list(pool.map(sample, j, chunksize=2))

        for tag, base, n, dam in [
            ("fit", 61000, 256, None),
            ("dev", 62000, 256, None),
            ("shift", 62000, 256, 0.5),
        ]:
            if not (D / f"{tag}.npz").exists():
                save(tag, fetch(jobs(base, n, dam)))
        poolrows = []
        screening = []
        for i in range(0, 4096, 128):
            rows = fetch(jobs(63000 + i, 128))
            for t in rows:
                u = t["y"][..., 8]
                ok = bool(u.max(1).min() and not u.min(0).max())
                screening.append((t["id"], int(ok)))
                if ok:
                    poolrows.append(t)
            print("screened", i + 128, len(poolrows), flush=True)
            if len(poolrows) >= 128:
                break
        np.savetxt(
            O / "screen.csv",
            screening,
            fmt="%d",
            delimiter=",",
            header="id,conflict",
            comments="",
        )
        assert len(poolrows) >= 128
        save("conflict", poolrows[:128])


if __name__ == "__main__":
    main()
