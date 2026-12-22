"""Diagnostic validation bank independent of training and visual readouts."""

from experiments.cpa_dynamic.prepare import (
    T,
    R,
    ref,
    init,
    mp,
    h5py,
    ProcessPoolExecutor,
    Path,
    hashlib,
    json,
    np,
)


from .cache import J, R


def local_init():
    ref.R = R
    ref.init()


def main():
    split = json.loads(Path("runs/gate2a/episodes.json").read_text())["splits"]
    skip = set(json.loads((T / "gpu0/probes.json").read_text())["val"])
    skip.update(json.loads((T / "validation.json").read_text())["episodes"])
    with h5py.File("/root/shared_wm_data/hf/datasets/pusht_expert_train.h5", "r") as f:
        length = f["ep_len"][:]
        ids = np.array(
            [
                v
                for v in np.random.default_rng(752013).permutation(split["val"])
                if length[v] >= 41 and v not in skip
            ][:128]
        )
        assert len(set(ids)) == 128 and not set(ids).intersection(
            split["train"] + split["test"]
        )
        offset = f["ep_offset"][:][ids] + (length[ids] - 40) // 2
        start = f["state"][:][offset]
        cmd = f["action"][:][offset[:, None] + np.arange(35)]
    assert np.isfinite(cmd).all()
    with ProcessPoolExecutor(
        3, mp_context=mp.get_context("spawn"), initializer=local_init
    ) as p:
        out = list(
            p.map(ref.episode, zip(range(40000, 40128), start, cmd), chunksize=3)
        )
    a, y, x, s, g, initial, goal = map(np.stack, zip(*out))
    assert a.shape == (128, 64, 25, 2) and np.isfinite(y).all()
    np.savez_compressed(
        R / "val.npz", actions=a, context=cmd[:, :10], source=s, target=g, visible=x
    )
    np.savez_compressed(J / "val_truth.npz", outcomes=y, initial=initial, goal=goal)
    meta = dict(
        episodes=ids.tolist(),
        offset=offset.tolist(),
        hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [R / "val.npz", J / "val_truth.npz"]
        },
    )
    (J / "validation.json").write_text(json.dumps(meta, indent=2))
    print("validation ready", y.shape)


if __name__ == "__main__":
    main()
