"""Reconstruct the scores from the saved weights and feature banks, independently of the optimizer."""

from .frozen import *
from .study import MODES, nn, T, success


@torch.no_grad()
def run(seed):
    init(seed, "replay")
    ds = [panel(k) for k in PANELS]
    if seed == 7520:
        np.savez(OUT / "probes.npz", source=np.concatenate([d["source"] for d in ds]))
    val = dict(np.load(R / "val.npz"))
    a = np.concatenate([d["actions"] for d in ds])[256:].repeat(2, 0)

    def pair(v):
        s = v[:, :2].reshape(-1, 192)
        return torch.stack([s, s, s, v[:, 2].repeat_interleave(2, 0)], 1)

    def collect(v, d):
        z = T(v["z"])
        n = T(v["n"])
        return torch.cat(
            [
                pair(z[:256]),
                n[:576],
                pair(z[256:]),
                pair(z[256:, [3, 4, 2]]),
                pair(d),
                n[768:],
            ]
        )

    x = np.vstack(
        [
            np.tile(fit.features(a, np.zeros((512, 10, 2)), None), (3, 1, 1)),
            fit.features(val["actions"][:, :32], val["context"], None),
        ]
    )
    summary = {}
    for key in ["B", "H", "S", "RC", "RF"]:
        modelpath = CACHE / f"{seed}_{key}_model.pt"
        w = torch.load(modelpath, weights_only=True)
        net = nn.Sequential(
            nn.Linear(w["mu"].numel(), 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, 5),
        ).cuda()
        net.load_state_dict(w["model"])
        d = T(np.load(CACHE / f"{seed}_{key}_damped.npy"))
        z = collect(np.load(CACHE / f"{seed}_{key}.npz"), d[0])
        if key == "B":
            h = collect(np.load(CACHE / f"{seed}_cls.npz"), d[1])
        for mode in [key] + (MODES if key == "B" else []):
            r = z
            if mode != key:
                v = z if mode == "latent" else h
                t = v[:1088]
                r = (
                    z
                    + ((v - t.mean((0, 1))) / t.std((0, 1)).clamp_min(0.01) @ w[mode])
                    * w["scale"]
                )
            q = r[1088:]
            t = torch.cat([q[:, 2], q[:, 3] - q[:, 2], q[:, 2] - q[:, 1]], 1)
            full = torch.cat([T(x), t[:, None].expand(-1, 32, -1)], 2)
            pred = success(net(((full - w["mu"]) / w["sd"]).clamp(-6, 6))).cpu().numpy()
            old = np.load(OUT / f"{seed}_{mode}_scores.npz")
            ref = np.vstack([old[k] for k in ["matched", "tint", "damped", "natural"]])
            np.testing.assert_allclose(pred, ref, atol=3e-6)
            np.testing.assert_array_equal(pred.argmax(1), ref.argmax(1))
            summary[mode] = dict(
                sha=digest(modelpath), error=float(abs(pred - ref).max())
            )
    write(OUT / f"{seed}_replay.json", summary)
    print(summary)


if __name__ == "__main__":
    run(int(sys.argv[1]))
