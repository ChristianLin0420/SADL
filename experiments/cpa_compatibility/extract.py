import sys
from .common import *
from experiments.cpa_capacity.transfer import getmodel, probes


@torch.no_grad()
def run(s):
    setup(f"extract{s}")
    models = {k: getmodel(s, k) for k in "BHS"}
    pending = ["fit", "dev", "paired", "natural", "conflict"]
    for cycle in range(1800):
        for tag in list(pending):
            if not (O / f"{tag}_truth.npz").is_file():
                continue
            out = D / f"{s}_{tag}.npz"
            if not out.exists():
                if tag == "natural":
                    img = np.stack(
                        [np.load(D / f"frame{i}.npy")[2:] for i in range(90000, 90512)]
                    )
                else:
                    d = np.load(D / f"{tag}.npz")
                    img = np.concatenate([d["x"], d["aim"][:, None]], 1)
                feat = {}
                for k in ("B" if tag == "fit" else "BHS"):
                    x = (
                        probes.features(models[k], img.reshape(-1, 224, 224, 3))
                        .reshape(2, len(img), -1, 192)
                        .astype("f")
                    )
                    feat[k] = x[0]
                    if k == "B":
                        feat["f"] = x[1]
                tmp = out.with_suffix(".tmp.npz")
                np.savez(tmp, **feat)
                tmp.replace(out)
                print(tag, len(img), torch.cuda.max_memory_allocated(), flush=True)
            pending.remove(tag)
        if not pending:
            return
        time.sleep(2)
    raise TimeoutError(str(pending))


if __name__ == "__main__":
    run(int(sys.argv[1]))
