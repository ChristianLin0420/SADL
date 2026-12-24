"""Exploratory decomposition. Hold the update norm, supervision scale and test batch fixed."""

from .correction import *


def run(s):
    setup(f"nullcheck{s}")
    design = images("design")
    x = images("fit")
    anchors = np.load("runs/visual/frames.npy", mmap_mode="r")[:4, 0].copy()
    a = load(s, "A")
    with torch.no_grad():
        v = probes.features(a, design.reshape(-1, 224, 224, 3))[0].reshape(-1, 2, 192)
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
            U, _ = protect(m, anchors)

            def pred(idx):
                z = encode(m, x[idx]).view(-1, 2, 192)
                return (z[:, 1] - z[:, 0]) @ W.T

            for j, (train, other, perm, test) in enumerate(
                np.random.default_rng(454).permutation(len(x)).reshape(16, 4, 16)
            ):
                h = pred(train)
                grads = [
                    proj(U, flat(0.5 * (h - t).square().mean(), p, True))
                    for t in [y[train, 0], y[perm, 0], torch.zeros_like(h)]
                ]
                z = pred(other)
                signal = proj(U, flat(-(z * y[other, 1]).mean(), p))
                with torch.no_grad():
                    before = pred(test)
                    target = y[test, 1]
                    original = [v.clone() for v in p]
                    for name, g in zip(
                        ["matched", "permuted", "zero", "targetonly"],
                        grads + [grads[0] - grads[2]],
                    ):
                        d = -0.002 * g / g.norm().clamp(min=1.0e-12)
                        add(p, d)
                        after = pred(test)
                        for w, o in zip(p, original):
                            w.copy_(o)
                        shrink = 0.5 * (before.square() - after.square()).mean()
                        align = ((after - before) * target).mean()
                        loss = (
                            0.5
                            * (
                                (before - target).square() - (after - target).square()
                            ).mean()
                        )
                        assert abs((loss - shrink - align).item()) < 2.0e-6
                        results.append(
                            dict(
                                seed=s,
                                kind=kind,
                                k=k,
                                i=j,
                                mode=name,
                                drop=loss.item(),
                                shrink=shrink.item(),
                                align=align.item(),
                                targetdot=g.dot(signal).item(),
                                norm=g.norm().item(),
                            )
                        )
            write(O / f"{s}_null.json", results)
            print(s, k, kind, len(results), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
