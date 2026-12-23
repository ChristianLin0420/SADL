from .common import *


def prepare():
    e = env()
    x = []
    g = []
    rgb = []
    ids = []
    for i in range(96000, 96256):
        pair, goal, im, *_ = scene(e, i)
        x.extend(pair)
        g.extend([goal] * 2)
        rgb.extend([im] * 2)
        ids.extend([i] * 2)
    for i in range(94000, 94256):
        f = np.load(D / f"pilot_{i}.npz")
        h = f["hit"].any(-1)
        if h.any(1).all() and not h.all(0).any():
            x.extend(f["x"])
            g.extend([f["goal"]] * 2)
            rgb.extend([np.load(R / f"frames_pilot_{i}.npz")["x"][2]] * 2)
            ids.extend([i] * 2)
    data = np.load("runs/visual/data.npz")
    X = np.load("runs/visual/frames.npy", mmap_mode="r")
    prev = np.zeros((len(x), 5, 2), "f")
    for k in [0, 1]:
        j = np.roll(np.arange(1280, 1536), k)
        x.extend(data["state"][1280:, 1])
        g.extend(data["state"][j, 6])
        rgb.extend(X[j, 6])
        ids.extend(data["ids"][1280:])
        prev = np.concatenate([prev, data["a"][1280:, 0]])
    np.savez(R / "test.npz", x=x, g=g, rgb=rgb, prev=prev, ids=ids)
    np.savez(D / "contexts.npz", x=x, g=g, prev=prev, ids=ids)


@torch.no_grad()
def run(tag):
    receipt("test" + tag)
    seed = int(tag[:4])
    arm = tag[5:]
    model = load(seed)

    def weights(key):
        return torch.load(
            R / "hf" / f"adapt{seed}_{key}" / "weights_epoch_1.pt",
            map_location="cpu",
            weights_only=True,
        )

    if arm.startswith("exp"):
        model.load_state_dict(
            torch.load(
                R / f"exp{seed}_{arm[3:]}.pt", map_location="cpu", weights_only=True
            )
        )
    elif arm in ["head", "body", "vision", "nonvision"]:
        base = weights("continue")
        for k, v in weights("cpa").items():
            part = (
                k.startswith(("encoder.", "projector."))
                if arm in ["vision", "nonvision"]
                else k.startswith("intent_actor.net.")
            )
            if part == (arm in ["head", "vision"]):
                base[k] = v
        model.load_state_dict(base)
    elif arm != "ref":
        model.load_state_dict(weights(arm))
    f = dict(np.load(R / "test.npz"))
    B = 64
    envs = [env() for _ in range(B)]
    out = []
    commands = []
    start = time.time()
    for j in range(0, len(f["x"]), B):
        es = envs[: len(f["x"][j : j + B])]
        for k, e in enumerate(es):
            q = j + k
            if q < 564:
                reset(e, f["x"][q], f["g"][q])
            else:
                e.reset(seed=901)
                e.block.velocity = (0.0, 0.0)
                e.block.angular_velocity = 0.0
                e._set_state(f["x"][q].copy())
                e._set_goal_state(f["g"][q].copy())
        g = code(model, f["rgb"][j : j + B])
        a = f["prev"][j : j + B]
        hits = []
        seq = []
        for step in range(10):
            z = code(model, np.stack([b.render() for b in es]))
            a = raw(model, z, g, a)
            seq.append(a.copy())
            hits.append([play(b, u)[0] for b, u in zip(es, a)])
        out.extend(np.array(hits).T)
        commands.extend(np.stack(seq, 1))
    h = np.array(out).any(1)
    np.savez_compressed(D / f"test{tag}.npz", hit=out, a=np.array(commands))
    print(
        tag,
        [p.mean() for p in np.split(h, [512, 564, 820])],
        time.time() - start,
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        prepare()
    else:
        for arg in sys.argv[1:]:
            run(arg)
