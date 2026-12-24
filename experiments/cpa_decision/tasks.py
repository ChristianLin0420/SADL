"""Fork common PushT starts. Only rendered colors inform candidates and fit labels."""

import os
import json
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor

D = Path("docs/mh_peira/conditional/decision/evidence")
R = Path("runs/decision")
N, C, T = 576, 192, 256


def visible(im):
    # Use interior and edge colors. A normalized radial third moment orients the T.
    r, g, b = im.astype(np.int16).transpose(2, 0, 1)

    def points(mask):
        y, x = np.nonzero(mask)
        if len(x) == 0:
            return np.array([[256.0, 256.0]])
        return (np.stack([x, y], 1) + 0.5) * (512 / 224)

    p = points((b - r > 120) & (g < 140))
    v = points((b - r >= 31) & (b - r <= 44) & (g - r >= 12) & (b - g >= 12))
    q = v - v.mean(0)
    axis = (q * (q * q).sum(1)[:, None]).mean(0)
    return np.r_[p.mean(0), v.mean(0), np.arctan2(axis[1], axis[0])]


def proposals(s, g, donor, rng):
    u = np.zeros((32, 25, 2), dtype=np.float32)
    delta = g[:2] - s[:2]
    # Waypoint paths in relative commands, then endpoint-corrected training donors.
    way = np.tile(s[2:4], (15, 1))
    way[0] = s[:2] + 0.5 * delta
    way[1:] += rng.normal(size=(14, 2)) * [52.0, 52.0]
    for i, w in enumerate(way, 1):
        h = 12 if i == 1 else rng.integers(8, 18)
        u[i, :h] = (w - s[:2]) / (41 * h)
        u[i, h:] = (g[:2] - w) / (41 * (25 - h))
    u[16:] = donor[rng.choice(len(donor), 16, replace=False)]
    u[16:] += (delta / 41 - u[16:].sum(1))[:, None, :] / 25
    return u.clip(-1, 1)


def distances(q, goal):
    pos = np.linalg.norm(q[..., :4] - goal[..., :4], axis=-1)
    a = abs(np.angle(np.exp(1j * (q[..., 4] - goal[..., 4]))))
    p = np.linalg.norm(q[..., :2] - goal[..., :2], axis=-1)
    b = np.linalg.norm(q[..., 2:4] - goal[..., 2:4], axis=-1)
    return np.stack([pos, a, p, b], -1)


def init():
    global env, donors
    from stable_worldmodel.envs.pusht import PushT

    env = PushT()
    donors = np.load("runs/visual/data.npz")["a"][:512, 2:].reshape(512, 25, 2)


def episode(job):
    i, start, commands = job
    rng = np.random.default_rng(73670 + i)
    start = start.astype(float)
    start[:2] += rng.uniform(-4, 4, 2)

    def reset(x):
        env.reset(seed=901)
        env._set_state(x.copy())
        return env._get_obs()

    reset(start)
    frames = [env.render().copy()]
    for t, u in enumerate(commands[:10]):
        env.step(u.copy())
        if t == 4:
            frames.append(env.render().copy())
    src = env._get_obs()
    current = reset(src)
    frames.append(env.render().copy())
    for u in commands[10:]:
        env.step(u.copy())
    goal = env._get_obs()
    frames.append(env.render().copy())
    s, g = map(visible, frames[2:])
    bank = proposals(s, g, donors, rng)
    if i >= N + C:
        raw = np.concatenate(
            [np.zeros_like(bank[:1]), donors[rng.choice(512, 31, False)]]
        )
        bank = np.concatenate([bank, raw])
    assert not np.any(np.all(bank == commands[None, 10:], axis=(1, 2)))
    rows, rgb = [], []
    for a in bank:
        prev = reset(src)
        np.testing.assert_allclose(prev, current, atol=1e-7)
        path, contact = 0.0, False
        for u in a:
            obs = env.step(u.copy())[0]["state"]
            path += np.linalg.norm(obs[:2] - prev[:2])
            prev = obs
            contact |= env.n_contact_points > 0
        rows.append(
            np.r_[obs, path, float(contact), float(env.eval_state(goal, obs)[0])]
        )
        rgb.append(visible(env.render()))
    np.save(R / f"frame{i}.npy", np.array(frames))
    return np.array(bank), np.array(rows), np.array(rgb), s, g, current, goal


def main():
    from experiments.pusht.data import Bank
    from experiments.preservation.bank import receipt
    import multiprocessing as mp

    D.mkdir(exist_ok=True, parents=True)
    R.mkdir(exist_ok=True, parents=True)
    device = receipt()
    b = Bank(dev=True)
    prev = json.loads(
        Path("docs/mh_peira/conditional/pusht/evidence/split.json").read_text()
    )
    prior = set(prev["episodes"])
    rng = np.random.default_rng(983121)
    ids = np.concatenate(
        [
            [
                e
                for e in rng.permutation(b.ids[k])
                if b.lengths[e] >= 41 and e not in prior
            ][:m]
            for k, m in [("train", N + C), ("test", T)]
        ]
    )
    assert len(set(ids)) == N + C + T and not prior.intersection(ids)
    offsets = b.offset[ids] + (b.lengths[ids] - 40) // 2
    start = b.file["state"][:][offsets]
    cmd = b.file["action"][:][offsets[:, None] + np.arange(35)]
    b.file.close()
    assert np.isfinite(cmd).all()
    (D / "tasks.json").write_text(
        json.dumps(
            dict(
                device=device,
                episodes=ids.tolist(),
                offset=offsets.tolist(),
                source=prev["source"],
                manifest=prev["manifest"],
                mean=prev["mean"],
                std=prev["std"],
                counts=[N, C, T],
            ),
            indent=2,
        )
    )
    with ProcessPoolExecutor(
        6, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        out = []
        for i, row in enumerate(
            pool.map(episode, zip(range(len(ids)), start, cmd), chunksize=3)
        ):
            out.append(row)
            if i % 64 == 0:
                print(i, flush=True)
    for name, sl in [("fit", slice(0, N + C)), ("test", slice(N + C, None))]:
        a, y, x, s, g, initial, goal = map(np.stack, zip(*out[sl]))
        v = distances(x, g[:, None])
        labels = np.stack(
            [
                (v[..., 0] < 20) & (v[..., 1] < np.pi / 9),
                v[..., 2] < 20,
                (v[..., 3] < 20) & (v[..., 1] < np.pi / 9),
                distances(x, s[:, None])[..., 3] > 5,
            ],
            -1,
        )
        np.savez_compressed(
            D / (name + ".npz"),
            actions=a,
            context=cmd[sl, :10],
            visible=x,
            source=s,
            target=g,
            labels=labels,
        )
        np.savez_compressed(
            D / (name + "_truth.npz"), outcomes=y, initial=initial, goal=goal
        )
    print("complete", flush=True)


if __name__ == "__main__":
    main()
