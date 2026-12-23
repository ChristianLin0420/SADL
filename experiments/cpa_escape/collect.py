"""Matched physical interventions for the two independent proposal families."""

from experiments.cpa_return.cache import *

T = R / "escape"


def mark(name):
    receipt("esc_" + name)
    (D / ("esc_" + name + ".json")).replace(T / (name + ".json"))


keys = ["ref", "continue", "actor", "bc", "cpa", "fork", "weighted", "replay"]


def actors():
    models = [load() for _ in keys]
    for tag, m in zip(keys[1:], models[1:]):
        m.load_state_dict(
            torch.load(
                R / f"hf/adapt3072_{tag}/weights_epoch_1.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
    return models


def source():
    f = h5py.File("/root/shared_wm_data/hf/datasets/pusht_expert_train.h5")
    n = f["ep_len"][:].astype(int)
    avoid = set(np.load("runs/visual/data.npz")["ids"]) | set(
        np.load(R / "ret/index.npy")[:, 0]
    )
    rng = np.random.default_rng(514034)
    ids = [i for i in rng.permutation(len(n)) if i not in avoid and n[i] >= 42][:3072]
    assert len(ids) == 3072
    return f, [(i, int(rng.integers(5, n[i] - 25))) for i in ids]


def native(f, ids):
    x = []
    goal = []
    rgb = []
    prev = []
    for i, s in ids:
        j = int(f["ep_offset"][i]) + s
        x.append(f["state"][j])
        goal.append(f["state"][j + 25])
        rgb.append(f["pixels"][[j, j + 25]])
        prev.append(f["action"][j - 5 : j])
    return map(np.asarray, (x, goal, rgb, prev))


def paired(e, ids):
    x = []
    g = []
    rgb = []
    for i in ids:
        xx, goal, pic, *_ = scene(e, i) if i < 121792 else context(e, i)
        for row in xx:
            reset(e, row, goal)
            rgb.append([e.render(), pic])
            x.append(row)
            g.append(goal)
    return np.array(x), np.array(g), np.array(rgb), np.zeros((len(x), 5, 2), "f")


@torch.no_grad()
def run(j, n):
    mark(f"collect{j}")
    f, index = source()
    models = actors()
    m = models[0]
    e = env()
    sims = {0: [PushT() for _ in range(120)], 1: [env() for _ in range(240)]}
    start = time.time()
    tasks = [(i, k) for i in range(288) for k in [1, 0] if k or i < 192]
    for i, k in tasks[j::n]:
        dest = T / "blocks" / f"{k}_{i:03d}.npz"
        if dest.exists():
            continue
        ids = (
            list(range(120000 + i * 8, 120008 + i * 8))
            if k
            else index[i * 16 : i * 16 + 16]
        )
        x, g, rgb, prev = paired(e, ids) if k else native(f, ids)
        plans = []
        for model in models:
            h = code(model, rgb.reshape(-1, 224, 224, 3)).reshape(-1, 2, 192)
            if not plans:
                z = h
            plans.append(plan(model, h[:, 0], h[:, 1], prev))
        a = np.concatenate([alternatives(plans[0]), np.stack(plans[1:], 1)], 1)
        if k:
            a = a.reshape(8, 30, 25, 2).repeat(2, 0)
        b, L = a.shape[:2]
        arr = a.reshape(-1, 25, 2)
        es = sims[k]
        vals = []
        for t in range(0, len(arr), len(es)):
            u = arr[t : t + len(es)]
            for l, sim in enumerate(es):
                r = (t + l) // L
                (reset if k else setup)(sim, x[r], g[r])
            h1, st = zip(*(play(sim, v) for sim, v in zip(es, u)))
            end = code(m, np.stack([sim.render() for sim in es]))
            u2 = plan(
                m, end, z[:, 1].repeat_interleave(L, 0)[t : t + len(es)], u[:, -5:]
            )
            h2, last = zip(*(play(sim, v) for sim, v in zip(es, u2)))
            vals.append(
                (
                    np.stack([h1, h2], 1),
                    end.cpu().numpy().astype("f2"),
                    np.asarray(st),
                    np.asarray(last),
                )
            )
        hits, targ, st, last = map(np.concatenate, zip(*vals))
        with dest.with_suffix(".part").open("wb") as out:
            np.savez_compressed(
                out,
                ids=ids,
                x=x,
                g=g,
                im=thumb(rgb),
                prev=prev,
                z=z.cpu().numpy(),
                a=a,
                hit=hits.reshape(b, L, 2).astype("i1"),
                target=targ.reshape(b, L, 192),
                st=st,
                last=last,
            )
        dest.with_suffix(".part").replace(dest)
        print(j, i, k, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
