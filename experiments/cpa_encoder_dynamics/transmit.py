"""Pairs from disjoint starts, independent banks and an actual finite update."""

from .correction import *


def run(g):
    setup(f"transmit{g}")
    while not (O / "design_banks.npz").exists():
        time.sleep(2)
    design = images("design")
    x = images("fit")
    anchors = np.load("runs/visual/frames.npy", mmap_mode="r")[:4, 0].copy()
    for s in [7540 + g, 7542 + g]:
        a = load(s, "A")
        with torch.no_grad():
            v = probes.features(a, design.reshape(-1, 224, 224, 3))[0].reshape(
                -1, 2, 192
            )
        results = []
        for kind in ("cue", "grid"):
            B, Q, rec = transform(kind, design, v)
            y = mat(raw("fit", kind, x) @ B)
            W = mat(Q)
            for k in ["101", "100", "A"]:
                m = load(s, k)
                p = params(m)
                for t in p:
                    t.requires_grad_(True)
                U, old = protect(m, anchors)

                def loss(idx, w):
                    z = encode(m, x[idx]).view(-1, 2, 192)
                    return 0.5 * ((z[:, 1] - z[:, 0]) @ W.T - y[idx, w]).square().mean()

                for j, idx in enumerate(
                    np.random.default_rng(454).permutation(len(x)).reshape(16, 4, 16)
                ):
                    first, second, third, test = idx
                    rawg = flat(loss(first, 0), p)
                    grad = proj(U, rawg)
                    same = proj(U, flat(loss(first, 1), p))
                    other = proj(U, flat(loss(second, 1), p))
                    d = -0.005 * grad / grad.norm().mul(2.5).clamp(min=1)
                    with torch.no_grad():
                        before = loss(test, 1)
                        repeat = loss(first, 1)
                        original = [w.clone() for w in p]
                        add(p, d)
                        after = loss(test, 1)
                        after2 = loss(first, 1)
                        err = (
                            (
                                encode(m, anchors)[:, :16]
                                .view(4, 8, 2)
                                .mean(1)
                                .flatten()
                                - old
                            )
                            .square()
                            .mean()
                            .sqrt()
                        )
                        for w, o in zip(p, original):
                            w.copy_(o)
                        results.append(
                            dict(
                                seed=s,
                                kind=kind,
                                k=k,
                                i=j,
                                rank=len(U),
                                drift=err.item(),
                                norm2=grad.dot(grad).item(),
                                raw2=rawg.dot(rawg).item(),
                                same=grad.dot(same).item(),
                                cross=grad.dot(other).item(),
                                pred=-d.dot(other).item(),
                                heldout=(before - after).item(),
                                within=(repeat - after2).item(),
                                start=before.item(),
                            )
                        )
                write(O / f"{s}_signal.json", results)
                print(s, kind, k, results[-1], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
