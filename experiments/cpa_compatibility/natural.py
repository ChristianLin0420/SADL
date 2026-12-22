from experiments.cpa_dynamic.prepare import (
    ref,
    T,
    h5py,
    np,
    json,
    mp,
    ProcessPoolExecutor,
    Path,
)
from experiments.cpa_interaction.cache import J
from .banks import D, O


def init():
    ref.R = D
    ref.init()


def main():
    split = json.loads(Path("runs/gate2a/episodes.json").read_text())["splits"]
    skip = set(json.loads((T / "gpu0/probes.json").read_text())["val"])
    for root in (T, J):
        skip.update(json.loads((root / "validation.json").read_text())["episodes"])
    with h5py.File("/root/shared_wm_data/hf/datasets/pusht_expert_train.h5", "r") as f:
        L = f["ep_len"][:]
        ids = np.array(
            [
                i
                for i in np.random.default_rng(753701).permutation(split["val"])
                if i not in skip and L[i] >= 41
            ][:512]
        )
        print("new natural starts", len(ids), flush=True)
        assert len(ids) == 512 and not set(ids) & set(split["train"] + split["test"])
        off = f["ep_offset"][:][ids] + (L[ids] - 40) // 2
        start = f["state"][:][off]
        cmd = f["action"][:][off[:, None] + np.arange(35)]
    with ProcessPoolExecutor(
        3, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        data = []
        for row in pool.map(
            ref.episode, zip(range(90000, 90512), start, cmd), chunksize=2
        ):
            data.append(row)
            if len(data) % 64 == 0:
                print(len(data), flush=True)
    a, y, x, s, g, initial, goal = map(np.stack, zip(*data))
    assert a.shape == (512, 64, 25, 2) and np.isfinite(y).all()
    np.savez_compressed(D / "natural.npz", actions=a[:, :32], context=cmd[:, :10])
    np.savez_compressed(
        O / "natural_truth.npz",
        y=y[:, :32],
        initial=initial,
        goal=goal,
        id=ids,
        offset=off,
        actions=a[:, :32],
    )


if __name__ == "__main__":
    main()
