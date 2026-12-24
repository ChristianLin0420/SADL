"""Independent controlled displacement probes with fixed fit goals."""

from .model import *
from experiments.cpa_capacity.transfer import getmodel, probes, core


@torch.no_grad()
def main(s):
    setup(f"probe{s}")
    params = torch.load(D / f"{s}_params.pt", weights_only=True)
    w, head = restore(s, "B")
    _, _, _, g, hist = data(s, "fit", w, head)
    psi = make_context(g, hist, params)
    probes.D = O / f"probe{s}"
    probes.D.mkdir(exist_ok=True)
    probes.R = Path("runs/cross")
    train, y, _, _, sweeps = probes.prepare(core.Bank(dev=True))
    tags = ["agent", "block", "rotation"]
    model = getmodel(s, "B")
    data0 = [T(probes.features(model, x)) for x in [train] + [sweeps[k] for k in tags]]
    out = {}
    for j, k in enumerate(names + ["B"]):
        v = 0 if k == "B" else params["v"][j]

        # Same fixed goal for training and testing, then average across 8 goals.
        def decode(b, eff):
            z = b[0]
            if k != "B":
                f = (
                    (z - w["center"]) / w["scale"]
                    if k == "zonly"
                    else (b[1] - w["hmu"]) / w["hsd"]
                )
                z = z + (f @ eff) * w["scale"]
            return z.cpu().numpy().astype("d")

        err = []
        for r in ([-1] if k == "B" else range(-1, 8)):
            eff = (
                None
                if k == "B"
                else v[0] + (0 if r < 0 else torch.einsum("d,dij->ij", psi[r], v[1:]))
            )
            x, *test = [decode(t, eff) for t in data0]
            scale = x.std(0).clip(1.0e-8)
            x = (x - x.mean(0)) / scale
            W = np.linalg.solve(x.T @ x + np.eye(192), x.T @ (y - y.mean(0)))
            e = []
            for i, t in enumerate(tags):

                def diff(a):
                    z = a[:, 2 * i : 2 * i + 2].reshape(24, 41, 2)
                    return z - z[:, :1]

                truth = diff(sweeps[t + "y"])
                e.append(
                    np.linalg.norm(diff((test[i] / scale) @ W) - truth, axis=(1, 2))
                    / np.linalg.norm(truth, axis=(1, 2))
                )
            err.append(e)
        out[k] = np.array(err)
    baseline = json.loads(
        Path(f"docs/mh_peira/conditional/capacity/{s}_sweep.json").read_text()
    )["B"]
    for i, k in enumerate(tags):
        np.testing.assert_allclose(out["B"][0, i], baseline[k], atol=1e-5)
    np.savez_compressed(O / f"{s}_probes.npz", **out)
    print("probes done", s)


if __name__ == "__main__":
    main(int(sys.argv[1]))
