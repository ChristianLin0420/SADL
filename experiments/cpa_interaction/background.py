"""Post-audit replication. Explicitly initialize renderer state before the very first frame."""

from . import scenes
from .scenes import *

COLOR = [248, 249, 245]
ALT = [241, 244, 249]


def fresh(job):
    env = tasks.env
    c = env.variation_space["background"]["color"]
    c.value[:] = COLOR
    x, aim, a, rgb, y, states, goal, h, alt, cmd = group(job)
    np.testing.assert_array_equal(x, alt)
    assert (x[:, 0, 0] == COLOR).all() and (aim[0, 0] == COLOR).all()
    shifted = []
    for t in states:
        env.reset(seed=901)
        env.block.velocity = (0.0, 0.0)
        env.block.angular_velocity = 0.0
        env._set_state(t.copy())
        c.value[:] = ALT
        shifted.append(env.render().copy())
    assert (np.stack(shifted)[:, 0, 0] == ALT).all()
    c.value[:] = COLOR
    return x, aim, a, rgb, y, h, np.stack(shifted)


def build():
    report = {}
    with ProcessPoolExecutor(
        4, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        for name, base in [("train", 0), ("rotation", 10000), ("translation", 20000)]:
            data = dict(np.load(R / f"{name}.npz"))
            jobs = [
                (
                    base + i,
                    (
                        "translation"
                        if name == "translation" or (name == "train" and i % 2)
                        else "rotation"
                    ),
                )
                for i in range(len(data["x"]))
            ]
            x, g, a, v, y, h, alt = map(
                np.stack, zip(*list(pool.map(fresh, jobs, chunksize=2)))
            )
            np.testing.assert_array_equal(x, data["alt"])
            np.testing.assert_array_equal(a, data["actions"])
            np.testing.assert_array_equal(v, data["rgb"])
            np.testing.assert_array_equal(read(J / f"{name}.json")["hashes"], h)
            # Keep original outcome cues locked. Only the input rendering is intervened on.
            diff = np.abs(np.stack([visible(u) for u in g]) - data["target"])
            if name != "train":
                np.testing.assert_array_equal(y, np.load(J / f"{name}_truth.npz")["y"])
            bad = np.where((x != data["x"]).any((1, 2, 3, 4)))[0]
            np.testing.assert_array_equal(
                bad, np.where((g != data["aim"]).any((1, 2, 3)))[0]
            )
            assert (x != alt).any((2, 3, 4)).all()
            path = R / f"clean_{name}.npz"
            np.savez_compressed(path, x=x, aim=g, alt=alt)
            report[name] = dict(
                indices=bad.tolist(),
                sha=digest(path),
                contexts=len(x),
                endpoint_cues_identical=True,
                goal_cue_max_diff=diff.max(0).tolist(),
            )
            print(name, bad, flush=True)
    write(J / "background.json", report)


def train_clean(s, key):
    from . import train

    assert key in ("RC", "RF")

    class Clean(train.Aux):
        def __init__(self, s, arm):
            super().__init__(s, arm[-1])
            d = np.load(R / "clean_train.npz")
            self.img = np.concatenate([d["x"], d["aim"][:, None]], 1)

    train.Aux = Clean
    train.main(s, [key])


def score_clean(g):
    from . import score

    old = score.paired

    def clean(s, k, net, d, w, source):
        axis = next(
            a
            for a in ["rotation", "translation"]
            if np.array_equal(d["actions"], np.load(R / f"{a}.npz")["actions"])
        )
        fixed = dict(d, **dict(np.load(R / f"clean_{axis}.npz")))
        # Preserve the weights and filenames of the audited replication.
        result = old(s, k, net, fixed, w, source)
        return result

    score.paired = clean
    score.KEYS = ["RC", "RF"]
    score.main(g)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "prepare":
        build()
    elif sys.argv[1] == "train":
        train_clean(int(sys.argv[2]), sys.argv[3])
    else:
        score_clean(int(sys.argv[2]))
