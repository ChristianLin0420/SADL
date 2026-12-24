"""Swap only the first five commands and keep the feedback reference fixed."""

from .common import *


@torch.no_grad()
def run(worker):
    receipt(f"prefix_{worker}")
    model = load()
    es = [env() for _ in range(64)]
    data = dict(np.load(R / "test.npz"))
    for s in range(3072, 3075):
        for arm in ["ref", "continue", "cpa", "weighted", "actor"]:
            if (s + int(arm in ("continue", "weighted"))) % 2 != worker:
                continue
            tag = f"{s}_{arm}"
            out = D / f"prefix_{tag}.npy"
            if out.exists():
                continue
            path = D / f"test{tag}.npz"
            while not path.exists():
                time.sleep(3)
            a0 = np.load(path)["a"][:512, 0]
            hits = []
            for j in range(0, 512, 64):
                for k, e in enumerate(es):
                    reset(e, data["x"][j + k], data["g"][j + k])
                g = code(model, data["rgb"][j : j + 64])
                a = a0[j : j + 64]
                h = []
                for t in range(10):
                    if t:
                        a = raw(
                            model, code(model, np.stack([e.render() for e in es])), g, a
                        )
                    h.append([play(e, u)[0] for e, u in zip(es, a)])
                hits.extend(np.array(h).T)
            np.save(out, hits)
            print(tag, np.array(hits).any(-1).sum(), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
