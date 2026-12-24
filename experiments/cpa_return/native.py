from .collect import *
import h5py, hdf5plugin


def inputs():
    f = h5py.File("/root/shared_wm_data/hf/datasets/pusht_expert_train.h5")
    index = []
    for k in [0, 1, 42]:
        q = json.loads((R / f"run/sadl3072_seed{k}/evaluation.txt.json").read_text())
        index.extend([(a["episode"], a["start_step"]) for a in q["episodes"]])
    sz = f["ep_len"][:].astype(int)
    avoid = set(np.load("runs/visual/data.npz")["ids"]) | set(u for u, v in index)
    rng = np.random.default_rng(472001)
    ids = [i for i in rng.permutation(len(sz)) if i not in avoid and sz[i] >= 41][:512]
    index.extend([(i, rng.integers(5, sz[i] - 25)) for i in ids])
    off = f["ep_offset"][:].astype(int)
    state = f["state"][:]
    act = f["action"][:]
    rgb = []
    prev = []
    xx = []
    gg = []
    for i, s in index:
        j = s + off[i]
        rgb.append(f["pixels"][[j, j + 25]])
        prev.append(np.pad(act[max(j - 5, off[i]) : j], ((max(0, 5 - s), 0), (0, 0))))
        xx.append(state[j])
        gg.append(state[j + 25])
    np.savez(T / "starts.npz", rgb=rgb, prev=prev, x=xx, g=gg, index=index)
    np.save(T / "index.npy", index)


def setup(b, x, g):
    b.reset(seed=901)
    b._set_state(x.copy())
    b._set_goal_state(g.copy())


@torch.no_grad()
def run(s):
    device(f"native{s}")
    m = load(s)
    data = dict(np.load(T / "starts.npz"))
    rgb = data["rgb"]
    records = []
    es = [PushT() for _ in range(128)]
    start = time.time()
    for j in range(0, len(rgb), 16):
        z = code(m, rgb[j : j + 16].reshape(-1, 224, 224, 3)).reshape(-1, 2, 192)
        a = alternatives(plan(m, z[:, 0], z[:, 1], data["prev"][j : j + 16]))
        u = a.reshape(-1, 25, 2)
        for k, b in enumerate(es[: len(u)]):
            setup(b, data["x"][j + k // 8], data["g"][j + k // 8])
        hit1, st = zip(*(play(b, v) for b, v in zip(es, u)))
        y = code(m, np.stack([b.render() for b in es[: len(u)]]))
        a2 = plan(m, y, z[:, 1].repeat_interleave(8, 0), u[:, -5:])
        h2, st2 = zip(*(play(b, v) for b, v in zip(es, a2)))
        records.append(
            (
                z.cpu().numpy(),
                a,
                np.array(hit1).reshape(-1, 8),
                np.array(h2).reshape(-1, 8),
                y.cpu().numpy().reshape(-1, 8, 192),
            )
        )
        if j % 160 == 0:
            print(s, j, time.time() - start, flush=True)
    d = {
        k: np.concatenate(v) for k, v in zip(("z", "a", "h1", "h2", "t"), zip(*records))
    }
    d["hit"] = (d["h1"] + d["h2"]) > 0
    ref = []
    for k in [0, 1, 42]:
        q = json.loads((R / f"run/sadl{s}_seed{k}/evaluation.txt.json").read_text())
        ref.extend([a["success"] for a in q["episodes"]])
    d["official"] = np.array(ref)
    np.savez_compressed(T / f"native{s}.npz", **d)
    print(
        "replay",
        s,
        (d["hit"][:300, 0] != ref).sum(),
        d["hit"][:300, 0].sum(),
        sum(ref),
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        inputs()
    else:
        run(int(sys.argv[1]))
