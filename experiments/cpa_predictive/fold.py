"""Compile a fixed affine swap and compare full-precision encoder and cached scores."""

from .cache import *
from experiments.cpa_encoder_dynamics.score import small
from experiments.cpa_decision import fit as f
from experiments.cpa_timing.score import fixed


def fold(l, G, d, row):
    W = l.weight.detach().cpu().double().numpy()
    b = l.bias.detach().cpu().double().numpy()
    u = G["U"] @ (d[:192] - G["C"] @ d[192:])
    v = G["W"] @ d[192:]
    return W + np.outer(row, W.T @ u + v), b + row * ((b - G["z"]) @ u - G["v"] @ v)


def main(s):
    setup(f"fold_{s}")
    f.T = 128
    fit = dict(np.load(f.D / "fit.npz"))
    val = dict(np.load("runs/cross/val.npz"))
    natural = dict(np.load(C / "natural.npz"))
    scores = {}
    for k in ["101", "A", "100", "H"]:
        src = O / f"proposal_{s}_{k}.npz"
        d = np.load(src)
        m = load(s, k)
        G = dict(np.load(O / f"{s}_{k}_map.npz"))
        ix = int(d["donor"])
        for j, name in enumerate(d["names"]):
            if j and k != "101":
                continue
            t0 = time.time()
            m = load(s, k)
            layer = m.projector.net[3]
            W, b = fold(layer, G, d["delta"][j], d["row"])
            if j == 0:
                np.savez_compressed(
                    O / f"compiled_{s}_{k}.npz",
                    weight=W.astype("f"),
                    bias=b.astype("f"),
                )
            W0 = layer.weight.cpu().numpy().astype("d")
            span = np.delete(G["U"], ix, axis=1)
            preserved = np.max(np.abs((W - W0).T @ span))
            assert preserved < 1e-7
            layer.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
            layer.bias.copy_(torch.as_tensor(b, dtype=torch.float32))

            def get(tag):
                return small(m, frames(tag))[0].astype("f")

            actual = small(m, np.load(R / "fresh.npz")["x"])[0].astype("f")
            orig = np.load(R / f"{s}_{k}_fresh.npz")["z"]
            x = np.load(R / f"pc{s}_{k}_fresh.npy")
            approx = orig + np.outer(x @ d["delta"][j], d["row"])
            delta = np.max(abs(actual - approx))
            res = np.max(abs((actual - orig) @ span))
            scores[k + "_" + name] = dict(
                fold=preserved,
                max_error=delta,
                max_protected=res,
                rmse=np.mean((actual - approx) ** 2) ** 0.5,
            )
            if k == "101":
                _, _, _, w = f.train_head(
                    s, fit, val, get("decision").reshape(-1, 4, 192)
                )
                pred = {
                    "natural": fixed(w, natural, get("natural").reshape(-1, 4, 192))
                }
                for tag in ["paired", "conflict"]:
                    zz = get(tag).reshape(-1, 3, 192)
                    u = np.stack([zz[:, :2]] * 3 + [zz[:, 2:].repeat(2, 1)], 2).reshape(
                        -1, 4, 192
                    )
                    a = np.load(C / f"{tag}.npz")["actions"]
                    banks = dict(
                        actions=a.repeat(2, 0),
                        context=np.zeros((2 * len(a), 10, 2), "f"),
                    )
                    pred[tag] = fixed(w, banks, u)
                out = O / f"compiled_{s}_{name}_scores.npz"
                np.savez_compressed(out, **pred)
                ref = np.load(O / f"decision_{s}_101_{name}.npz")
                for tag in pred:
                    scores[k + "_" + name][tag] = int(
                        np.sum(pred[tag].argmax(-1) != ref[tag + "_refit"].argmax(-1))
                    )
            print(s, k, name, time.time() - t0, scores[k + "_" + name], flush=True)
            write(O / f"fold_{s}.json", scores)


if __name__ == "__main__":
    main(int(sys.argv[1]))
