"""Replay the same training commands to obtain color-agnostic patch responses."""

from .scenes import *
from . import scenes


def replay(i):
    captured = []
    original = scenes.visible

    def capture(im):
        captured.append(
            im[..., 1].reshape(16, 14, 16, 14).mean((1, 3)).reshape(256) / 255
        )
        return original(im)

    scenes.visible = capture
    try:
        x, aim, commands, v, *_ = group((i, "translation" if i % 2 else "rotation"))
    finally:
        scenes.visible = original
    assert len(captured) == 64
    return commands, v, np.array(captured).reshape(2, 32, 256)


def main():
    data = np.load(R / "train.npz")
    with ProcessPoolExecutor(
        3, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        a, v, patch = map(
            np.stack, zip(*list(pool.map(replay, range(256), chunksize=2)))
        )
    np.testing.assert_array_equal(data["actions"], a)
    np.testing.assert_array_equal(data["rgb"], v)
    p = np.random.default_rng(752000).normal(size=(256, 8))
    p = np.linalg.qr(p)[0]
    y = patch @ p
    np.save(R / "pixels.npy", y)
    write(
        J / "patches.json",
        dict(sha=digest(R / "pixels.npy"), rerendered=16384, matched=True),
    )
    print("matched patches", y.shape)


if __name__ == "__main__":
    main()
