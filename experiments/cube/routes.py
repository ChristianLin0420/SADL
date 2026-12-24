"""Simulator interventions with no model-dependent scene selection."""

import numpy as np
import mujoco
from .data import env, ROOT
from experiments.pusht.design import digest, freeze


def main():
    e = env()
    d = e._data
    m = e._model
    obj = m.body("object_0").id
    bodies = m.geom_bodyid
    arm = np.array([m.body(i).name.startswith("ur5e/") for i in range(m.nbody)])
    rng = np.random.default_rng(24834)
    starts = np.load(ROOT / "qdev.npy")
    rules = []
    for factor in ["cube", "arm"]:
        scenes = []
        for k in range(240):
            q = starts[k % 32, 0].copy()
            q[0] += rng.uniform(-0.24, 0.24)
            q[14:16] = rng.uniform([0.32, -0.13], [0.53, 0.13])
            axis = k % 2
            if factor == "cube":
                q[14 + axis] = [0.425, 0][axis]
            e.set_state(q, np.zeros(20))
            centre = e.compute_ob_info()["proprio/effector_pos"]
            if centre[2] < 0.09:
                continue
            path = []
            for t in np.linspace(-1, 1, 41):
                v = q.copy()
                if factor == "cube":
                    v[14 + axis] += t * (0.115 if axis else 0.098)
                else:
                    v[0] += 0.20 * t
                e.set_state(v, np.zeros(20))
                info = e.compute_ob_info()
                hand = info["proprio/effector_pos"]
                block = info["privileged/block_0_pos"]
                if np.linalg.norm(hand - block) < 0.08 or any(
                    arm[bodies[i]] != arm[bodies[j]] for i, j in d.contact.geom
                ):
                    break
                im = e.render()
                seg = e.render(segmentation=True)
                mask = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                visible = mask & (bodies[seg[..., 0].clip(0, len(bodies) - 1)] == obj)
                y, x = np.where(visible)
                if (
                    len(x) < 50
                    or min(y.min(), x.min()) < 2
                    or max(y.max(), x.max()) > 221
                ):
                    break
                path.append((im.copy(), np.r_[block, hand], len(x), v))
            if len(path) != 41:
                continue
            images, states, area, pos = map(np.stack, zip(*path))
            if len({x.tobytes() for x in images}) != 41:
                continue
            a, b = [0, 3] if factor == "cube" else [3, 0]
            assert np.max(np.ptp(states[:, b : b + 3], axis=0)) < 1e-8
            span = np.linalg.norm(states[-1, a : a + 3] - states[0, a : a + 3])
            if span < 0.05 or area.min() < 0.70 * area.max():
                continue
            scenes.append((images, states, area, pos))
            print(factor, len(scenes), k, area.min(), round(span, 4), flush=True)
            if len(scenes) == 24:
                break
        assert len(scenes) == 24
        path = ROOT / (factor + "_routes.npz")
        np.savez(
            path,
            **dict(
                zip(["images", "states", "area", "qpos"], map(np.stack, zip(*scenes)))
            ),
        )
        rules.append(
            dict(
                factor=factor,
                sha=digest(path),
                min_visible=int(min(x[2].min() for x in scenes)),
            )
        )
    e._renderer.close()
    e.close()
    freeze(ROOT / "scenes.json", rules)


if __name__ == "__main__":
    main()
