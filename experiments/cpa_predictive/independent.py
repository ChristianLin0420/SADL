"""Post-selection diagnostic only. No model changes or hyperparameter search."""

from .exchange import *


def run(s):
    setup(f"independent{s}")
    for k in ["101", "100", "A", "H"]:
        g, h = [t(np.load(R / f"pc{s}_{k}_{tag}.npy")) for tag in ["fit", "fresh"]]
        ys, coeff = target("fit", g, "main")
        ts, _ = target("fresh", h, "main", coeff)
        p = np.load(O / f"proposal_{s}_{k}.npz")
        donor = int(p["donor"])
        n = 768
        data = json.loads((O / f"{s}_{k}_main.json").read_text())
        # The same residualizer is applied at all roots. Frozen directions, no refit.
        c = np.where(p["names"] == "joint")[0][0]
        d = t(p["delta"][c])
        ix = [i for i in range(192) if i != donor]

        def Z(x):
            return torch.stack([x[:, donor], x[:, donor] + x @ d], 1)

        out = dict(
            train_energy=cpu(Z(g[:n]).square().mean(0)),
            fresh_energy=cpu(Z(h).square().mean(0)),
        )
        for j, (y, test, norm) in enumerate(zip(ys, ts, data["norm"])):
            m = y[:n].mean((0, 1))
            co = g[:n, ix].T @ (y[:n].mean(1) - m) / n

            def cross(G, T):
                v = T.mean(1) - m - G[:, ix] @ co
                return Z(G).T @ v / len(G)

            a = cross(g[n:1408], y[n:1408])
            b = cross(g[1408:], y[1408:])
            c1 = cross(h[:512], test[:512])
            c2 = cross(h[512:], test[512:])

            def val(x, y):
                q = (x * y).sum(1) / norm
                return (q[1] - q[0]).item()

            out[f"selected{j}"] = val(a, b)
            out[f"fresh{j}"] = val(c1, c2)
            out[f"transfer{j}"] = val((a + b) / 2, (c1 + c2) / 2)
            out[f"mse{j}"] = 2 * out[f"transfer{j}"] - val((a + b) / 2, (a + b) / 2)
            assert (
                abs(out[f"selected{j}"] - data["chosen"][["state", "interaction"][j]])
                < 1e-7
            )
        # Keep evaluation labels, drop protection for the eight leading coordinates.
        order = [*range(8, 192), *range(8), *range(192, g.shape[1])]
        u, v = g[:, order], h[:, order]
        q, names, vec, norm = build(s, k, u, ys, "unprotected")
        r = score(u, v, ys, ts, q, names, vec, norm)
        out["unprotected"] = r["risk"][:, 0] - r["risk"][:, 1]

        def read(tag):
            return t(np.load(R / f"{s}_{k}_{tag}.npz")["h"])

        a, b = read("fit"), read("fresh")
        center = a.mean(0)
        a, b = a - center, b - center
        readout = torch.linalg.pinv(a, rtol=1.0e-6)
        for j, (y, test, scale) in enumerate(zip(ys, ts, norm)):
            pred = b @ readout @ (y.mean(1) - y.mean((0, 1))) + y.mean((0, 1))
            out[f"pre{j}"] = cpu(
                ((test[:, 0] - pred) * (test[:, 1] - pred))
                .sum(1)
                .reshape(-1, 2)
                .mean(1)
                / scale
            )
        np.savez_compressed(O / f"check_{s}_{k}.npz", **out)
        print(s, k, out["selected1"], out["fresh1"], out["transfer1"], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
