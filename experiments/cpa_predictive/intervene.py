"""Stratified common command indices. Simulator variables only generate interventions and check resets."""

import numpy as np, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments.cpa_interaction import scenes
from experiments.cpa_interaction.background import COLOR
from experiments.cpa_decision import tasks

R = Path("runs/cpa_predictive")


def init():
    scenes.init()
    tasks.env.variation_space["background"]["color"].value[:] = COLOR


def reset(x):
    env = tasks.env
    env.reset(seed=901)
    env.block.velocity = (0.0, 0.0)
    env.block.angular_velocity = 0.0
    env._set_state(x.copy())
    np.testing.assert_allclose(env._get_obs(), x, atol=1e-6, rtol=0)
    return env.render().copy()


def fresh(i):
    rng = np.random.default_rng([8734, i])
    a = rng.uniform(0, 2 * np.pi)
    d = np.array([np.cos(a), np.sin(a)])
    n = np.r_[-d[1], d[0]]
    center = rng.uniform(226, 286, 2)
    p = center - d * rng.uniform(148, 175) + n * rng.uniform(-16, 16)
    phi = rng.uniform(0, 2 * np.pi)
    delta = rng.uniform(0.15, 0.42)
    off = rng.uniform(8, 22)
    states = np.array(
        [
            np.r_[
                p,
                center + (v * n * off if i % 2 else 0.0),
                (phi + (v * delta if i % 2 == 0 else 0.0)) % (2 * np.pi),
                0.0,
                0.0,
            ]
            for v in (-1, 1)
        ]
    )
    return states, np.stack([reset(x) for x in states])


def summary(im):
    a = im.reshape(16, 14, 16, 14, 3).mean((1, 3))
    return (
        np.r_[a.reshape(8, 2, 8, 2, 3).mean((1, 3)).ravel(), a.mean(2).ravel()].astype(
            "f"
        )
        / 255
    )


def block(job):
    i, states = job
    rng = np.random.default_rng(7540005)
    mid = rng.normal(256, 39, (16, 2))
    end = rng.normal(256, 39, (16, 2))
    k = rng.integers(10, 20, 16)
    out = []
    cmd = []
    imgs = []
    p = states[0, :2]
    assert np.array_equal(p, states[1, :2])
    for b in (0, 1):
        r = np.random.default_rng([7540010, i, b])
        A = (
            np.stack(
                [
                    np.repeat(
                        np.stack([(m - p) / (n * 41), (e - m) / ((25 - n) * 41)]),
                        [n, 25 - n],
                        0,
                    )
                    for m, e, n in zip(
                        mid + r.normal(0, 6, (16, 2)), end + r.normal(0, 6, (16, 2)), k
                    )
                ]
            )
            .clip(-1, 1)
            .astype("f")
        )
        cmd.append(A)
        panel = []
        for x in states:
            row = []
            for j, u in enumerate(A):
                img = reset(x)
                if b == 0 and j == 0:
                    imgs.append(img)
                values = []
                for t, a in enumerate(u):
                    tasks.env.step(a.copy())
                    if t in (11, 24):
                        values.append(summary(tasks.env.render()))
                row.append(values)
            panel.append(row)
        out.append(panel)
    return (
        np.stack(imgs),
        np.stack(cmd),
        np.array(out, dtype="f2"),
        np.stack([summary(im) for im in imgs]),
    )


def main():
    with ProcessPoolExecutor(
        8, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        idx = np.arange(92000, 92512)
        states, x = map(np.stack, zip(*pool.map(fresh, idx, chunksize=8)))
        np.savez_compressed(R / "fresh.npz", states=states, x=x, id=idx)
        print("fresh ready", flush=True)
        for tag in ("fit", "fresh", "dev"):
            d = np.load(
                (R if tag == "fresh" else Path("runs/compatibility")) / f"{tag}.npz"
            )
            X = d["x"]
            s = d["states"]
            ids = d["id"]
            for start in range(0, len(s), 128):
                dest = R / f"bank_{tag}_{start}.npz"
                if dest.exists():
                    continue
                sl = slice(start, start + 128)
                imgs, cmd, y, state = map(
                    np.stack, zip(*pool.map(block, zip(ids[sl], s[sl]), chunksize=2))
                )
                assert np.array_equal(imgs, X[sl])
                tmp = dest.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, id=ids[sl], commands=cmd, Y=y, state=state)
                tmp.replace(dest)
                print(tag, start, y.shape, flush=True)


if __name__ == "__main__":
    main()
