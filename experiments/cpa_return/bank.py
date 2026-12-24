"""Fixed proposal-source sensitivity with a common 3072 continuation."""

from .cache import *
from .fit import Net


@torch.no_grad()
def run(g):
    device(f"bank{g}")
    keys = ["ref", "continue", "actor", "bc", "cpa", "fork", "weighted", "replay"]
    actors = [load() for k in keys]
    for a, m in zip(keys[1:], actors[1:]):
        m.load_state_dict(
            torch.load(
                R / f"hf/adapt3072_{a}/weights_epoch_1.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
    m = actors[0]
    nets = {}
    for arm in ["mse", "setloss", "cpa", "rank", "frozen"]:
        for s in (3072, 3073, 3074):
            net = Net(arm).cuda().eval()
            net.load_state_dict(
                torch.load(T / "models" / f"{s}_{arm}.pt", weights_only=True)
            )
            nets[arm + str(s)] = net
    if g == 1:
        f = np.load(T / "starts.npz")
        rgb, prev, x, goal = [f[k][300:] for k in ["rgb", "prev", "x", "g"]]
        es = [PushT() for _ in range(128)]
    else:
        files = [np.load(T / "roots" / f"{i}.npz") for i in range(99000, 99256)]
        rgb = np.stack([f["rgb"][[0, 2, 1, 2]] for f in files]).reshape(
            512, 2, 224, 224, 3
        )
        x = np.concatenate([f["x"] for f in files])
        prev = np.zeros((512, 5, 2), "f")
        goal = np.stack([f["g"] for f in files]).repeat(2, 0)
        es = [env() for _ in range(128)]
    records = []
    for j in range(0, 512, 16):
        frames = rgb[j : j + 16].reshape(-1, 224, 224, 3)
        zs = [code(model, frames).reshape(16, 2, -1) for model in actors]
        z = zs[0]
        a = np.stack(
            [
                plan(model, h[:, 0], h[:, 1], prev[j : j + 16])
                for model, h in zip(actors, zs)
            ],
            1,
        )
        u = a.reshape(128, 25, 2)
        for k, e in enumerate(es):
            (setup if g else reset)(e, x[j + k // 8], goal[j + k // 8])
        h1, _ = zip(*(play(e, v) for e, v in zip(es, u)))
        end = code(m, np.stack([e.render() for e in es]))
        cont = plan(m, end, z[:, 1].repeat_interleave(8, 0), u[:, -5:])
        h2, _ = zip(*(play(e, v) for e, v in zip(es, cont)))
        p = predict(m, z.cpu().numpy(), a)
        d = dict(a=a, y=(np.array(h1) + np.array(h2) > 0).reshape(16, 8))
        for name, n in nets.items():
            d[name] = (
                n(
                    z,
                    z.new_tensor(thumb(rgb[j : j + 16])),
                    z.new_tensor(a),
                    z.new_tensor(p),
                )[0]
                .cpu()
                .numpy()
            )
        records.append(d)
        if j % 128 == 0:
            print(j, flush=True)
    np.savez_compressed(
        T / f"bank{g}.npz",
        keys=keys,
        **{k: np.concatenate([r[k] for r in records]) for k in records[0]},
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
