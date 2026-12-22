"""Create new-seed feature banks and measure the exact original sweeps."""

from .solve import *
from experiments.cpa_margin.frozen import model, probes, core, panel
from experiments.cpa_interaction.cache import digest, read


def getmodel(s, k):
    if s < 7530:
        if k != "A":
            return model(s, k)
        from experiments.cpa_margin.frozen import load

        state = load(s, "A")["model"]
    else:
        path = D / f"{s}_{k}.pt"
        assert digest(path) == read(O / f"{s}_{k}_train.json")["sha"]
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    m = core.pilot_model(core.pilot_cell(s, 64), 10)[0].cuda().eval()
    state.pop("gate", None)
    m.load_state_dict(state)
    return m


def study(s, k):
    m = getmodel(s, k)

    def image(p):
        return np.concatenate([p["x"], p["aim"][:, None]], 1)

    @torch.no_grad()
    def feature(x):
        return (
            probes.features(m, x.reshape(-1, 224, 224, 3))
            .reshape(2, len(x), -1, 192)
            .astype("f")
        )

    old_data = feature(
        np.concatenate([image(panel(t)) for t in ["train", "rotation", "translation"]])
    )
    np.save(D / f"{s}_old_{k}.npy", old_data)
    if k == "A":
        return
    frames = np.stack(
        [
            np.load(folder / f"frame{i}.npy")
            for folder, ids in [(fit.R, range(768)), (R, range(40000, 40128))]
            for i in ids
        ]
    )
    n = feature(frames)
    assert n.shape == (2, 896, 4, 192)
    np.savez(D / f"{s}_{k}.npz", n=n[0])
    if k == "B":
        np.savez(D / f"{s}_cls.npz", n=n[1])
    for tag in ["fit", "dev", "conflict", "arm", "shift", "tint"]:
        z = feature(image(np.load(D / f"{tag}.npz")))
        np.save(D / f"{s}_{tag}_{k}.npy", z)
    print("transferred", s, k)


def probes_for(s):
    w, _ = restore(s, "B")
    upd = torch.load(D / f"{s}_updates.pt", weights_only=True)
    probes.D = O / f"probe{s}"
    probes.D.mkdir(exist_ok=True)
    probes.R = R
    train, y, _, _, sweeps = probes.prepare(core.Bank(dev=True))
    tags = ["agent", "block", "rotation"]
    out = {}
    for k in ["A", "B", "H", "S"]:
        m = getmodel(s, k)
        data = [T(probes.features(m, x)) for x in [train] + [sweeps[t] for t in tags]]
        for mode in [k] + (MODES if k == "B" else []):

            def convert(b):
                z = b[0]
                if mode != k:
                    f = (
                        (z - w["center"]) / w["scale"]
                        if mode in ("zonly", "privileged_z")
                        else (b[1] - w["hmu"]) / w["hsd"]
                    )
                    z = z + (f @ upd[mode]) * w["scale"]
                return z.cpu().numpy().astype("d")

            z, *features = map(convert, data)
            scale = z.std(0).clip(1.0e-8)
            x = (z - z.mean(0)) / scale
            coef = np.linalg.solve(x.T @ x + np.eye(192), x.T @ (y - y.mean(0)))
            out[mode] = {}
            for i, tag in enumerate(tags):
                pred = (features[i] - z.mean(0)) / scale @ coef + y.mean(0)

                def diff(a):
                    v = a[:, 2 * i : 2 * i + 2].reshape(24, 41, 2)
                    return v - v[:, :1]

                truth = diff(sweeps[tag + "y"])
                err = np.linalg.norm(diff(pred) - truth, axis=(1, 2)) / np.linalg.norm(
                    truth, axis=(1, 2)
                )
                out[mode][tag] = err.tolist()
                if mode == k and s < 7530:
                    prior = read(J / "score" / f"{s}_{k}.json")["probe"]["Z"][tag][
                        "error"
                    ]
                    np.testing.assert_allclose(err, prior, atol=1.0e-5)
    (O / f"{s}_sweep.json").write_text(json.dumps(out))
    print("probes", s)


if __name__ == "__main__":
    s = int(sys.argv[1])
    setup(f"{s}_extract_{sys.argv[2]}")
    for k in sys.argv[2:]:
        if k == "sweep":
            probes_for(s)
        else:
            study(s, k)
