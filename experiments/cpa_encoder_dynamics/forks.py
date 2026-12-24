"""Rebranch existing matched training starts, without consulting past outcomes."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from pathlib import Path
from experiments.cpa_interaction import scenes
from experiments.cpa_decision import tasks
from experiments.cpa_interaction.background import COLOR

D = Path("runs/encoder_dynamics")
O = Path("docs/mh_peira/conditional/encoder_dynamics")


def block(job):
    i, states = job
    env = tasks.env
    env.variation_space["background"]["color"].value[:] = COLOR
    p = states[0, :2]
    assert np.array_equal(p, states[1, :2])
    # Independent robot-relative 25-step paths, generated without labels or goals.
    out = []
    cmds = []
    hits = []
    feat = []
    imgs = []
    for bank in range(2):
        rng = np.random.default_rng([754000, i, bank])
        mid = rng.normal(256, 37, (16, 2))
        end = rng.normal(256, 39, (16, 2))
        k = rng.integers(10, 20, 16)
        a = (
            np.stack(
                [
                    np.repeat(
                        np.stack([(m - p) / (n * 41), (w - m) / ((25 - n) * 41)]),
                        [n, 25 - n],
                        0,
                    )
                    for m, w, n in zip(mid, end, k)
                ]
            )
            .clip(-1, 1)
            .astype("f")
        )
        cmds.append(a)
        u = a.reshape(16, 5, 5, 2).mean(2)
        feat.append(np.c_[u[:, [0, 2, 3, 4]].reshape(16, 8)])
        data = []
        contact = []
        for x in states:
            row = []
            events = []
            for j, cmd in enumerate(a):
                env.reset(seed=901)
                env.block.velocity = (0.0, 0.0)
                env.block.angular_velocity = 0.0
                env._set_state(x.copy())
                np.testing.assert_allclose(env._get_obs(), x, atol=1e-6, rtol=0)
                if bank == 0 and j == 0:
                    imgs.append(env.render().copy())
                hit = False
                for step in cmd:
                    env.step(step.copy())
                    hit |= env.n_contact_points > 0
                im = env.render().copy()
                y = tasks.visible(im)
                # Fixed generic spatial features independent of the colored object cues.
                grid = im.reshape(8, 28, 8, 28, 3).mean((1, 3)).ravel() / 255
                row.append(np.r_[y[:4] / 100, np.sin(y[4]), np.cos(y[4]), grid])
                events.append(hit)
            data.append(row)
            contact.append(events)
        out.append(data)
        hits.append(contact)
    A = np.array(feat).astype("d")
    y = np.array(out)
    t = np.einsum("bia,bic->bac", y[:, 1] - y[:, 0], A - A.mean(1, keepdims=True)) / 15
    return np.stack(imgs), np.array(cmds), t, np.array(hits), A


def main():
    with ProcessPoolExecutor(
        5, mp_context=mp.get_context("spawn"), initializer=scenes.init
    ) as pool:
        for tag in ("fit", "dev"):
            raw = np.load("runs/compatibility/" + tag + ".npz")
            rows = []
            for r in pool.map(block, zip(raw["id"], raw["states"]), chunksize=3):
                rows.append(r)
                if len(rows) % 128 == 0:
                    print(tag, len(rows), flush=True)
            imgs, cmd, t, hits, A = map(np.stack, zip(*rows))
            assert np.array_equal(imgs, raw["x"])
            np.savez_compressed(
                O / f"{tag}_banks.npz",
                actions=cmd,
                t=t.astype("f"),
                hits=hits,
                features=A,
                id=raw["id"],
            )
            print("saved", tag, hits.mean(), flush=True)


if __name__ == "__main__":
    main()
