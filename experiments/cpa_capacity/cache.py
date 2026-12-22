from .common import *
from experiments.cpa_margin.frozen import probes, model, load, core, panel
import sys


@torch.no_grad()
def run(s, tag, keys):
    setup(f"{s}_{tag}")
    if tag == "old":

        def images(k):
            d = panel(k)
            return np.concatenate([d["x"], d["aim"][:, None]], 1)

        x = np.concatenate([images(t) for t in ("train", "rotation", "translation")])
    else:
        p = np.load(D / f"{tag}.npz")
        x = np.concatenate([p["x"], p["aim"][:, None]], 1)
    for k in keys:
        if k == "A":
            m = core.pilot_model(core.pilot_cell(s, 64), 10)[0].cuda().eval()
            m.load_state_dict(load(s, "A")["model"])
        else:
            m = model(s, k)
        z = (
            probes.features(m, x.reshape(-1, 224, 224, 3))
            .reshape(2, len(x), 3, 192)
            .astype("f")
        )
        if tag == "old" and k == "B":
            for j, name in enumerate(["B", "cls"]):
                np.testing.assert_allclose(
                    z[j], np.load(M / f"{s}_{name}.npz")["z"][:, :3], atol=2e-5
                )
        np.save(D / f"{s}_{tag}_{k}.npy", z)
        print(s, k, tag, z.shape, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], sys.argv[3:])
