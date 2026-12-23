"""All-factor endpoint probes, independent-bank residual covariance and swap diagnostics."""

from .score import *


def rotation(m, train, y, d):
    f = small(m, train)
    b = small(m, d["rotation"])
    u = d["rotationy"][:, 4:].reshape(-1, 41, 2)
    v = u - u[:, :1]
    G = np.random.default_rng(7540).normal(size=(192, 384)) / np.sqrt(192)
    out = {}
    for j, layer in enumerate(["Z", "H"]):
        a = f[j]
        t = b[j]

        def aug(x):
            return np.c_[x, (x @ G).clip(0)]

        for key, p in [
            ("lin", ridge(a, y[:, 4:], t)),
            ("relu", ridge(aug(a), y[:, 4:], aug(t))),
        ]:
            p = p.reshape(-1, 41, 2)
            out[layer + key] = (
                np.linalg.norm(p - p[:, :1] - v, axis=(1, 2))
                / np.linalg.norm(v, axis=(1, 2))
            ).tolist()
    return out


def run(g):
    setup(f"extra{g}")
    xx = {t: images(t) for t in ["fit", "dev"]}
    des = images("design")
    responses = {
        k: {tag: raw(tag, k, v) for tag, v in xx.items()}
        for k in ("cue", "grid", "direct")
    }
    data = np.load("runs/cross/new_sweeps.npz")
    train, y, _ = inputs()
    for cycle, s in enumerate([7540 + g, 7542 + g, 7540]):
        todo = (
            ["A", "101", "100", "H", "111", "110", "011", "010", "001", "000"]
            if cycle < 2
            else [k + "_off" for k in arms[g::2]]
        )
        v = small(load(s, "A"), des)[0].reshape(-1, 2, 192)
        bases = {k: transform(k, des, v) for k in responses}
        while todo:
            for k in list(todo):
                dest = O / f"repr_{s}_{k}.json"
                if dest.exists():
                    todo.remove(k)
                    continue
                if not (O / f"{s}_{k}.json").exists():
                    continue
                m = load(s, k)
                z = {}
                for tag, x in xx.items():
                    vv = small(m, x).reshape(2, len(x), 2, 192)
                    z[tag] = vv[:, :, 1] - vv[:, :, 0]
                res = {}
                for kind, (B, Q, rec) in bases.items():
                    u, t = (responses[kind][tag] @ B for tag in ["fit", "dev"])
                    for j, l in enumerate(["Z", "H"]):
                        a, b = z["fit"][j], z["dev"][j]

                        def dot(r):
                            return (r[:, 0] * r[:, 1]).mean(1)

                        def risk(p):
                            err = t - p[:, None]
                            return dict(
                                cross=dot(err).tolist(),
                                plain=(err.mean(1) ** 2).mean(1).tolist(),
                            )

                        pred = ridge(a, u.mean(1), b)
                        out = dict(zero=dot(t).tolist(), refit=risk(pred), spectrum=rec)
                        if j == 0:
                            out["fixed"] = risk(b @ Q.T)
                        res[l + "_" + kind] = out
                res["rotation"] = rotation(m, train, y, data)
                write(dest, res)
                print(s, k, flush=True)
                todo.remove(k)
            if todo:
                time.sleep(3)


if __name__ == "__main__":
    run(int(sys.argv[1]))
