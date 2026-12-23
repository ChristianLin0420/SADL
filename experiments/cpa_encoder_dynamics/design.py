from .forks import *
from experiments.cpa_capacity import banks as b


def generate(j):
    v = b.sample((j, "rotation" if j % 2 == 0 else "translation", None))
    return block((j, v["states"]))


def main():
    idx = np.arange(85000, 85256)
    with ProcessPoolExecutor(
        3, mp_context=mp.get_context("spawn"), initializer=scenes.init
    ) as pool:
        imgs, cmd, t, hits, A = map(
            np.stack, zip(*pool.map(generate, idx, chunksize=4))
        )
    np.save(D / "design.npy", imgs)
    np.savez_compressed(
        O / "design_banks.npz",
        actions=cmd,
        t=t.astype("f"),
        hits=hits,
        features=A,
        id=idx,
    )
    print("saved design", imgs.shape)


if __name__ == "__main__":
    main()
