"""Additional diagnostic of action use in the trained model, without a fitted scorer."""

from .score import *


def main(g):
    receipt(7520 + g, "native")
    val = dict(np.load(R / "val.npz"))
    meta = read(f.D / "tasks.json")
    frames = np.stack(
        [np.load(R / f"frame{i}.npy") for i in range(40000, 40128)]
    ).reshape(-1, 8, 224, 224, 3)
    todo = [(s, k) for k in KEYS + ["K", "RC", "RF"] for s in [7520 + g, 7522 + g]]
    while todo:
        for s, k in list(todo):
            file = OUT / f"{s}_{k}_native.npy"
            if not (J / f"{s}_{k}.json").exists():
                continue
            if not file.exists():
                assert read(J / f"{s}_{k}.json")["sha"] == digest(cp(s, k))
                net = loadnet(s, k)
                if k == "S":
                    gate = torch.load(cp(s, k), map_location="cpu", weights_only=False)[
                        "model"
                    ]["gate"].cuda()
                    raw = net.predict
                    net.predict = lambda z, a: z + gate * raw(z, a)
                z = core.extract(net, frames).reshape(-1, 4, 192)
                with torch.no_grad():
                    cost = f.evaluate(net, z, val, slice(None), meta)
                assert cost.shape == (128, 64) and np.isfinite(cost).all()
                np.save(file, cost)
                print(s, k, "native", flush=True)
                del net
            todo.remove((s, k))
        if todo:
            time.sleep(10)


if __name__ == "__main__":
    main(int(sys.argv[1]))
