"""Whole-episode assignment, simulator-derived contacts and immutable task list."""

import hashlib
from types import SimpleNamespace
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from experiments.pusht.design import freeze, digest, problems, windows
from .frames import ROOT, DEST, SHA

SEEDS = tuple(range(4300, 4312))
ARMS = "AELS"
PCTS = [0, 1, 2] + list(range(5, 101, 5))
FRAMES = np.linspace(0, 200, 64).round().astype(int)


def env():
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

    e = CubeEnv(
        env_type="single",
        ob_type="states",
        multiview=False,
        width=224,
        height=224,
        visualize_info=False,
        terminate_at_goal=True,
    )
    e.reset(seed=4299)
    return e


def collision(e):
    ids = e._model.geom_bodyid
    body = e._model.body("object_0").id
    pads = {
        i
        for i in range(e._model.nbody)
        if e._model.body(i).name.startswith("ur5e/robotiq/")
        and e._model.body(i).name.endswith("pad")
    }
    assert pads

    def check():
        for a, b in e._data.contact.geom:
            x, y = ids[a], ids[b]
            if (x == body and y in pads) or (y == body and x in pads):
                return True
        return False

    return check


def prepare():
    import engine  # noqa: F401
    from utils import RawZeroActionProcessor, make_episode_split_manifest

    assert DEST.stat().st_size == 101942558720
    with h5py.File(DEST, rdcc_nbytes=32 << 20) as f:
        n = f["ep_len"][:].astype(int)
        off = f["ep_offset"][:]
        assert len(n) == 10000 and np.all(n == 201)
        assert np.array_equal(off, np.r_[0, n.cumsum()[:-1]])
        assert np.array_equal(f["ep_idx"][:], np.repeat(np.arange(len(n)), n))
        assert np.array_equal(f["step_idx"][:], np.tile(np.arange(201), len(n)))
        q, v, a = f["qpos"][:], f["qvel"][:], f["action"][:]
        assert len(
            set(hashlib.sha256(t.tobytes()).digest() for t in q.reshape(len(n), -1))
        ) == len(n)
        assert np.isfinite(a.reshape(len(n), 201, -1)[:, :200]).all()
        p = f["privileged_block_0_pos"][:]
        np.testing.assert_allclose(q[:, 14:17], p, atol=1e-5)
        g = f["proprio_effector_pos"][:]
        ids = np.random.default_rng(24834).permutation(len(n)).tolist()
        split = dict(
            train=ids[:8000],
            fit=ids[8000:8500],
            val=ids[8500:9000],
            test=ids[9000:9950],
            plan=sorted(ids[9950:]),
        )
        tasks = problems(n, split["plan"], 50)
        for name, plan in [
            ("planner", split["plan"]),
            ("smoke", sorted(split["val"][:2])),
        ]:
            m = make_episode_split_manifest(
                SimpleNamespace(lengths=n),
                dataset_name="ogbench/cube_single_expert",
                seed=24834,
            )
            m.pop("ratios")
            m.pop("split_sha256")
            m["splits"] = dict(
                train=split["train"], test=plan, val=sorted(set(ids[8000:]) - set(plan))
            )
            freeze(ROOT / (name + ".json"), m)
        freeze(ROOT / "split.json", split)
        train = np.isin(f["ep_idx"][:], split["train"])
        stats = RawZeroActionProcessor.fit(a[train])
        starts = windows(n, split["train"])
        steps = len(starts) // 512 * 2
        print("windows", len(starts), steps, flush=True)
        e = env()
        check = collision(e)
        replay = []
        for j in split["val"][:12]:
            i = j * 201 + 40
            e.reset(seed=j)
            e.set_state(q[i], v[i])
            im = e.render()
            e.set_target_pos(0, p[i + 25], q[i + 25, 17:21])
            assert np.array_equal(e.render(), im)
            reset_im = np.abs(im.astype(float) - f["pixels"][i]).mean()
            now = e.compute_ob_info()
            assert np.linalg.norm(now["proprio/effector_pos"] - g[i]) < 0.002
            e.step(a[i])
            u = e.compute_ob_info()
            err = np.linalg.norm(u["proprio/effector_pos"] - g[i + 1])
            replay.append(
                dict(
                    episode=j,
                    mae_px=float(reset_im),
                    arm_error_m=float(err),
                    cube_error_m=float(
                        np.linalg.norm(u["privileged/block_0_pos"] - p[i + 1])
                    ),
                )
            )
        print("replay", replay[:3], flush=True)
        assert np.median([r["arm_error_m"] for r in replay]) < 0.005
        assert np.median([r["mae_px"] for r in replay]) < 10
        force = f["proprio_gripper_contact"][:].ravel()
        opening = f["proprio_gripper_opening"][:].ravel()
        info = {}
        for name in ("fit", "val", "test"):
            idx = np.array(split[name])[:, None] * 201 + FRAMES
            ix = idx.ravel()
            contact = np.empty(len(ix), bool)
            for k, i in enumerate(ix):
                e.set_state(q[i], v[i])
                contact[k] = check()
            free = (~contact) & (np.linalg.norm(g[ix] - p[ix], axis=1) >= 0.05)
            assert contact.sum() > 100 and free.sum() > 100 and p[ix, 2].std() > 0.002
            # Previous three primitive commands, always from the same episode.
            prior = ix[:, None] - np.arange(3, 0, -1)
            hist = np.where(
                (prior >= ix[:, None] // 201 * 201)[:, :, None], a[prior.clip(0)], 0
            )
            target = np.c_[p[ix], g[ix]]
            controls = np.c_[g[ix], opening[ix], hist.reshape(len(ix), -1)]
            np.savez(
                ROOT / (name + ".npz"),
                idx=ix,
                y=target,
                controls=controls,
                contact=contact,
                free=free,
                force=force[ix],
            )
            info[name] = dict(
                n=len(ix),
                n_contact=int(contact.sum()),
                n_free=int(free.sum()),
                height_sd=float(p[ix, 2].std()),
                force_only=int(((force[ix] > 0) & ~contact).sum()),
                contact_no_force=int((contact & (force[ix] == 0)).sum()),
            )
            print(name, info[name], flush=True)
        for name, arr in [
            ("actions", a),
            ("starts", starts),
            ("qdev", q[np.array(split["val"][:32])[:, None] * 201 + np.arange(201)]),
        ]:
            np.save(ROOT / (name + ".npy"), arr)
        e._renderer.close()
        e.close()
        freeze(
            ROOT / "data.json",
            dict(
                sha=SHA,
                modified=DEST.stat().st_mtime_ns,
                split=digest(ROOT / "split.json"),
                steps=steps,
                tail=int(len(starts) - steps * 256),
                mean=stats.mean_.tolist(),
                std=stats.scale_.tolist(),
                support=info,
                planning=tasks,
                replay=replay,
                fields={k: list(f[k].shape) for k in f},
            ),
        )


if __name__ == "__main__":
    prepare()
