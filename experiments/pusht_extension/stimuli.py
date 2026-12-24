"""Controlled, independent translations and forked simulator challenges."""

import hashlib
import itertools
import numpy as np
from stable_worldmodel.envs.pusht import PushT


def poses(factor):
    for axis, side, offset, angle in itertools.product(
        (0, 1), (0, 1), (-20, 0, 20), (0.0, np.pi / 2)
    ):
        path = np.zeros((41, 7))
        path[:, 4] = angle
        if factor == "agent":
            path[:, :2] = [80 + offset, 256]
            path[:, 2:4] = [330, 256]
            path[:, 1] = np.linspace(150, 362, 41)
        else:
            path[:, :2] = [450, 256]
            path[:, 2:4] = [180 + offset, 256]
            path[:, 3] = np.linspace(170, 342, 41)
        if side:
            path[:, [0, 2]] = 512 - path[:, [0, 2]]
        if not axis:
            path = path[:, [1, 0, 3, 2, 4, 5, 6]]
        yield path


def scenes():
    env = PushT()
    result = {}
    for factor in ("agent", "block"):
        images = []
        paths = list(poses(factor))
        for path in paths:
            env.reset(seed=901)
            hashes = set()
            for state in path:
                env._set_state(state)
                np.testing.assert_allclose(env._get_obs()[:5], state[:5], atol=1e-5)
                for body in (env.agent, env.block):
                    for shape in body.shapes:
                        b = shape.bb
                        if min(b.left, b.bottom) < 8 or max(b.right, b.top) > 503:
                            raise ValueError("out of bounds")
                if any(env.space.shape_query(shape) for shape in env.agent.shapes):
                    raise ValueError("contact")
                img = env.render().copy()
                hashes.add(hashlib.sha256(img.tobytes()).digest())
                images.append(img)
            if len(hashes) != len(path):
                raise ValueError("duplicate image")
        result[factor] = (np.stack(images), np.array(paths))
    env.close()
    return result


def starts(bank):
    eps = bank.probes["test"][0]
    assert len(set(eps)) == 512
    return bank.offset[eps] + (bank.lengths[eps] - 40) // 2


def forks(bank):
    env = PushT()
    env.render_action = False
    start = starts(bank) + 30
    raw = np.stack([bank.file["action"][i : i + 5] for i in start])
    assert np.isfinite(raw).all()
    images, errors, delta = [], [], []
    for i in range(128):
        state = bank.file["state"][start[i]]
        pair = []
        for a in (raw[i], raw[i - 1]):
            env.reset(seed=901)
            env._set_state(state.copy())
            for cmd in a:
                env.step(cmd.copy())
            pair.append(env._get_obs()[:4].copy())
            images.append(env.render().copy())
        errors.append(pair[0] - bank.file["state"][start[i] + 5, :4])
        delta.append(pair[0] - pair[1])
    env.close()
    return np.stack(images), np.array(errors), np.array(delta)
