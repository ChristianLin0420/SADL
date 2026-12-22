"""Restore the original controlled sweeps, refitting each linear probe identically."""

from .frozen import *
from .study import MODES, paired, T


@torch.no_grad()
def run(seed):
    init(seed, "sweep")
    w = torch.load(CACHE / f"{seed}_B_model.pt", weights_only=True)

    def fit_stats(k):
        a = np.load(CACHE / f"{seed}_{k}.npz")
        b = torch.cat([paired(T(a["z"][:256])), T(a["n"][:576])])
        return b.mean((0, 1)), b.std((0, 1)).clamp_min(0.01)

    stats = [fit_stats(k) for k in ["B", "cls"]]
    probes.D = OUT / f"probe{seed}"
    probes.D.mkdir(exist_ok=True)
    probes.R = R
    train, y, _, _, sweeps = probes.prepare(core.Bank(dev=True))
    net = model(seed, "B")

    def extract(x):
        return T(probes.features(net, x))

    tags = ["agent", "block", "rotation"]
    data = [extract(x) for x in [train] + [sweeps[k] for k in tags]]
    result = {}
    for key in ["B"] + MODES:

        def convert(b):
            j = int(key != "latent")
            mu, sd = stats[j]
            r = b[0]
            if key != "B":
                r = r + ((b[j] - mu) / sd @ w[key]) * w["scale"]
            return r.cpu().numpy().astype("d")

        z, *features = map(convert, data)
        scale = z.std(0).clip(1e-8)
        x = (z - z.mean(0)) / scale
        coef = np.linalg.solve(x.T @ x + np.eye(192), x.T @ (y - y.mean(0)))
        result[key] = {}
        for i, tag in enumerate(tags):
            pred = (features[i] - z.mean(0)) / scale @ coef + y.mean(0)

            def diff(a):
                v = a[:, 2 * i : 2 * i + 2].reshape(24, 41, 2)
                return v - v[:, :1]

            truth = diff(sweeps[tag + "y"])
            err = np.linalg.norm(diff(pred) - truth, axis=(1, 2)) / np.linalg.norm(
                truth, axis=(1, 2)
            )
            result[key][tag] = err.tolist()
            if key == "B":
                old = read(J / "score" / f"{seed}_B.json")["probe"]["Z"][tag]["error"]
                np.testing.assert_allclose(err, old, atol=1.0e-5)
        print(key, [np.mean(v) for v in result[key].values()])
    write(OUT / f"{seed}_sweep.json", result)


if __name__ == "__main__":
    run(int(sys.argv[1]))
