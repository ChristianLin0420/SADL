"""Matched pose interventions. All proposals are fixed before rendering any outcome."""

from .cache import *
from experiments.cpa_decision import tasks
import multiprocessing as mp


def init():
    tasks.init()
    tasks.env.render_action = False


def group(job):
    i, axis = job
    rng = np.random.default_rng(7520000 + i)
    env = tasks.env

    def reset(x):
        env.reset(seed=901)
        env.block.velocity = (0.0, 0.0)
        env.block.angular_velocity = 0.0
        env._set_state(x.copy())
        obs = env._get_obs()
        np.testing.assert_allclose(obs, x, atol=1.0e-6, rtol=0)
        full = np.r_[
            obs, env.block.velocity.x, env.block.velocity.y, env.block.angular_velocity
        ]
        np.testing.assert_allclose(full[7:], 0, atol=1.0e-7)
        assert not any(env.space.shape_query(sh) for sh in env.agent.shapes)
        return hashlib.sha256(full.tobytes()).hexdigest()

    def play(x, cmd):
        h = reset(x)
        touch = False
        for u in cmd:
            state = env.step(u.copy())[0]["state"]
            touch |= env.n_contact_points > 0
        return h, state.copy(), env.render().copy(), float(touch)

    a = rng.uniform(0, 2 * np.pi)
    d = np.array([np.cos(a), np.sin(a)])
    n = np.r_[-d[1], d[0]]
    center = rng.uniform(226, 286, 2)
    p = center - d * rng.uniform(148, 175) + n * rng.uniform(-16, 16)
    phi = rng.uniform(0, 2 * np.pi)
    delta = rng.uniform(0.15, 0.42)
    offset = rng.uniform(8, 22)
    states = np.array(
        [
            np.r_[
                p,
                center + (v * n * offset if axis == "translation" else 0.0),
                (phi + (v * delta if axis == "rotation" else 0.0)) % (2 * np.pi),
                0.0,
                0.0,
            ]
            for v in (-1, 1)
        ]
    )
    assert np.array_equal(states[0, :2], states[1, :2])
    mid = center + rng.uniform(-25, 25) * n
    finish = center + d * rng.uniform(0, 50) + n * rng.uniform(-25, 25)

    def path(q, w, k):
        return (
            np.repeat(
                np.stack([(q - p) / (k * 41), (w - q) / ((25 - k) * 41)]),
                [k, 25 - k],
                axis=0,
            )
            .clip(-1, 1)
            .astype("f")
        )

    # Independent unlisted goal action, a random source pose and symmetric jitter.
    goal_command = path(mid, finish, 16)
    bank = [np.zeros_like(goal_command)]
    for j in range(31):
        scale = [5, 17, 42, 72][j % 4]
        bank.append(
            path(
                mid + rng.normal(size=2) * scale,
                finish + rng.normal(size=2) * scale * 0.3,
                int(rng.integers(10, 20)),
            )
        )
    bank = np.stack(bank)[rng.permutation(32)]
    assert (
        len(np.unique(bank, axis=0)) == 32
        and not ((bank == goal_command).all((1, 2))).any()
    )
    anchor = rng.integers(2)
    _, goal, aim, _ = play(states[anchor], goal_command)
    out = []
    img = []
    rgb = []
    hashes = []
    alt = []
    for x in states:
        h = reset(x)
        hashes.append(h)
        img.append(env.render().copy())
        env.variation_space["background"]["color"].value[:] = [248, 249, 245]
        alt.append(env.render().copy())
        obs = []
        cue = []
        for u in bank:
            sig, y, im, hit = play(x, u)
            assert sig == h
            cue.append(visible(im))
            obs.append(np.r_[y, hit, float(env.eval_state(goal, y)[0])])
        out.append(obs)
        rgb.append(cue)
    return (
        np.stack(img),
        aim,
        bank,
        np.stack(rgb),
        np.array(out),
        states,
        goal,
        np.array(hashes),
        np.stack(alt),
        goal_command,
    )


def main(name):
    n = 256 if name == "train" else 128
    base = {"train": 0, "rotation": 10000, "translation": 20000}[name]
    with ProcessPoolExecutor(
        4, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        rows = []
        for j, row in enumerate(
            pool.map(
                group,
                [
                    (
                        base + i,
                        (
                            "translation"
                            if name == "translation" or (name == "train" and i % 2)
                            else "rotation"
                        ),
                    )
                    for i in range(n)
                ],
                chunksize=2,
            )
        ):
            rows.append(row)
            if j % 32 == 0:
                print(name, j, flush=True)
    x, aim, a, rgb, y, states, goal, h, alt, cmd = map(np.stack, zip(*rows))
    assert len(np.unique(h)) == 2 * n and np.isfinite(y).all()
    src = np.array([[visible(v) for v in pair] for pair in x])
    g = np.array([visible(v) for v in aim])
    dist = tasks.distances(rgb, g[:, None, None, :])
    score = np.stack(
        [
            (dist[..., 0] < 20) & (dist[..., 1] < np.pi / 9),
            (dist[..., 3] < 20) & (dist[..., 1] < np.pi / 9),
            tasks.distances(rgb, src[:, :, None, :])[..., 3] > 5,
        ],
        axis=-1,
    )
    file = R / (name + ".npz")
    np.savez_compressed(
        file,
        x=x,
        aim=aim,
        actions=a,
        rgb=rgb,
        source=src,
        target=g,
        labels=score,
        alt=alt,
    )
    meta = dict(
        n=n,
        base=base,
        sha=digest(file),
        hashes=h.tolist(),
        proxy=score.mean((0, 1, 2)).tolist(),
        rollouts=int(n * 64),
        goal_rollouts=n,
    )
    if name != "train":
        truth = J / (name + "_truth.npz")
        np.savez_compressed(
            truth,
            y=y,
            states=states,
            goal=goal,
            actions=a,
            goal_commands=cmd,
            labels=score,
        )
        meta.update(truth=digest(truth))
    write(J / f"{name}.json", meta)
    print("ready", name, n)


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
