from .frozen import *


@torch.no_grad()
def run(s, kind):
    init(s, kind)
    if kind == "damped":
        x = np.concatenate(
            [image(dict(np.load(CACHE / f"{k}.npz"))) for k in PANELS[1:]]
        )
        for key in ["B", "H", "S", "RC", "RF"]:
            v = (
                probes.features(model(s, key), x.reshape(-1, 224, 224, 3))
                .reshape(2, -1, 5, 192)
                .astype("f")
            )
            np.save(CACHE / f"{s}_{key}_damped.npy", v)
            print(s, key, v.shape)
        return
    x = np.concatenate([image(panel(k)) for k in PANELS])
    frames = np.stack(
        [
            np.load(folder / f"frame{i}.npy")
            for folder, ids in [(fit.R, range(768)), (R, range(40000, 40128))]
            for i in ids
        ]
    )
    m = model(s, "B")
    z, h = (
        probes.features(m, x.reshape(-1, 224, 224, 3))
        .reshape(2, -1, 5, 192)
        .astype("f")
    )
    n, c = (
        probes.features(m, frames.reshape(-1, 224, 224, 3))
        .reshape(2, -1, 4, 192)
        .astype("f")
    )
    old = np.load(CACHE / f"{s}_B.npz")
    np.testing.assert_allclose(z, old["z"], atol=1e-5)
    np.testing.assert_allclose(n, old["n"], atol=1e-5)
    np.savez(CACHE / f"{s}_cls.npz", z=h, n=c)
    print(s, n.shape, h.shape)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
