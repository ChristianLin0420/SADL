"""Fresh, paired nuisance shifts. Same geometry labels, camera, no contacts."""

from experiments.pusht_extension.stimuli import poses, PushT
from .common import *


def build():
    env = PushT()
    out = {}
    for name in ("rotation", "agent", "block"):
        ims = []
        paths = []
        for j in range(24):
            if name == "rotation":
                path = np.zeros((41, 7))
                path[:, :4] = [
                    52 + 7 * (j % 4),
                    415 + 4 * (j % 5),
                    220 + 17 * (j % 6),
                    210 + 23 * (j // 6),
                ]
                path[:, 4] = np.arange(41) * 2 * np.pi / 41 + 0.021
            else:
                path = list(poses(name))[j].copy()
                path[:, 0] += 9
                path[:, 1] -= 7
                path[:, 2] -= 7
                path[:, 3] += 9
            paths.append(path)
            env.reset(seed=901)
            col = env.variation_space["background"]["color"]
            rgb = np.array([246 + (j % 4), 244 + (j % 6), 249 + (j % 3)])
            col.value[:] = rgb
            np.testing.assert_array_equal(col.value, rgb)
            for state in path:
                env.block.velocity = (0.0, 0.0)
                env.block.angular_velocity = 0.0
                env._set_state(state.copy())
                np.testing.assert_allclose(env._get_obs()[:5], state[:5], atol=1.0e-5)
                assert not any(env.space.shape_query(sh) for sh in env.agent.shapes)
                for body in (env.agent, env.block):
                    for shape in body.shapes:
                        b = shape.bb
                        assert min(b.left, b.bottom) > 0 and max(b.right, b.top) < 512
                ims.append(env.render().copy())
        out[name] = np.stack(ims)
        out[name + "y"] = probes.label(np.stack(paths))
    env.close()
    np.savez_compressed(R / "new_sweeps.npz", **out)
    atomic_json(
        T / "new_scenes.json",
        dict(sha=sha(R / "new_sweeps.npz"), frames=len(ims) * 3, paths=72),
    )


if __name__ == "__main__":
    build()
