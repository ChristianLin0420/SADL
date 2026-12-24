"""Hold pose, command bank and goal fixed while perturbing the pusher."""

from .banks import *


def play(job):
    states, actions, goal = job
    states = states.copy()
    env = tasks.env

    def reset(z):
        env.reset(seed=901)
        env.block.velocity = (0.0, 0.0)
        env.block.angular_velocity = 0.0
        env._set_state(z.copy())
        np.testing.assert_allclose(env._get_obs(), z, atol=1.0e-6)
        assert not any(env.space.shape_query(sh) for sh in env.agent.shapes)
        env.variation_space["background"]["color"].value[:] = COLOR

    direction = states[:, 2:4].mean(0) - states[0, :2]
    # Small tangential displacement. Same sign for both poses.
    shift = 8 * np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    rows = []
    images = []
    alts = []
    for z in states:
        reset(z)
        env.variation_space["background"]["color"].value[:] = ALT
        alts.append(env.render().copy())
        z[:2] += shift
        reset(z)
        images.append(env.render().copy())
        out = []
        for command in actions:
            reset(z)
            for u in command:
                y = env.step(u.copy())[0]["state"]
            out.append(np.r_[y, 0, float(env.eval_state(goal, y)[0])])
        rows.append(out)
    return states, images, rows, alts


if __name__ == "__main__":
    d = dict(np.load(D / "dev.npz"))
    with ProcessPoolExecutor(
        4, mp_context=mp.get_context("spawn"), initializer=scenes.init
    ) as pool:
        result = pool.map(play, zip(d["states"], d["actions"], d["goal"]), chunksize=2)
        z, x, y, tint = map(np.stack, zip(*result))
    np.testing.assert_array_equal(z[:, :, 2:], d["states"][:, :, 2:])
    for key, img, out in [("arm", x, y), ("tint", tint, d["y"])]:
        np.savez_compressed(
            D / f"{key}.npz", x=img, aim=d["aim"], actions=d["actions"], y=out
        )
    np.savez_compressed(O / "arm_truth.npz", states=z, y=y)
    print("complete", y[..., 8].mean())
