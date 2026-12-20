"""Counterfactual diagnostic with fixed pusher, target and commands inside each scene pair."""

from .core import *
from experiments.cpa_decision import tasks
from stable_worldmodel.envs.pusht import PushT


def main():
    env = PushT()
    rng = np.random.default_rng(1624)
    donors = np.load(OLD / "data.npz")["a"][:512, 2:].reshape(512, 25, 2)
    frames = []
    options = []
    outcome = []
    for j in range(24):
        env.reset(seed=901)
        base = np.array(
            [
                100.0,
                254.0 + (j % 3 - 1) * 16,
                287.0,
                246.0 + j % 4 * 7,
                2 * np.pi * j / 24,
                0.0,
                0.0,
            ]
        )

        def reset(x):
            env._set_state(x.copy())
            return env._get_obs()

        def roll(x, u):
            reset(x)
            for a in u:
                obs = env.step(a.copy())[0]["state"]
            return obs.copy()

        reset(base)
        im = env.render().copy()
        u = np.tile(np.array([0.23, rng.uniform(-0.035, 0.035)]), (25, 1))
        goal = roll(base, u)
        aim = env.render().copy()
        bank = tasks.proposals(tasks.visible(im), tasks.visible(aim), donors, rng)
        for angle in (0.0, np.pi / 2):
            x = base.copy()
            x[4] = (x[4] + angle) % (2 * np.pi)
            reset(x)
            assert not any(env.space.shape_query(sh) for sh in env.agent.shapes)
            img = env.render().copy()
            frames.append([img, img, img, aim])
            options.append(bank)
            d = tasks.distances(np.stack([roll(x, a) for a in bank]), goal)
            outcome.append((d[:, 0] < 20) & (d[:, 1] < np.pi / 9))
    env.close()
    assert np.array_equal(np.array(options)[::2], np.array(options)[1::2])
    np.savez_compressed(
        R / "paired.npz",
        frames=frames,
        actions=options,
        target=outcome,
        context=np.zeros((48, 10, 2)),
    )
    atomic_json(D / "paired.json", dict(sha=sha(R / "paired.npz"), pairs=24))


if __name__ == "__main__":
    main()
