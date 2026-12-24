"""Diagnostic only. Decompose learned response error at a fixed learned command basis."""

from .train import *


def main():
    torch.set_num_threads(1)

    def raw(a):
        return np.concatenate(
            [
                a.reshape(len(a), 32, -1),
                a.cumsum(2)[:, :, 4::5].reshape(len(a), 32, -1),
            ],
            -1,
        )

    def center(x, axis):
        return x - x.mean(axis, keepdims=True)

    panels = ["rotation", "translation"]
    d = {k: dict(np.load(R / f"{k}.npz")) for k in ["train", *panels]}

    def normalize(k, fn):
        a = fn(d["train"])
        ax = tuple(range(a.ndim - 1))
        return ((fn(d[k]) - a.mean(ax)) / a.std(ax, ddof=1).clip(0.01)).clip(-5, 5)

    command = lambda u: raw(u["actions"])
    train = normalize("train", command).astype("f")
    targets = {k: normalize(k, response) for k in panels}
    commands = {
        k: torch.tensor(normalize(k, command), dtype=torch.float32) for k in panels
    }
    out = {}
    for s in seeds:
        for key in ["EC", "EF", "C", "F", "N", "W", "D", "Y", "P", "Q", "RC", "RF"]:
            path = F / f"{s}_{key}_readout.pt"
            if not path.exists():
                continue
            net = Response(8).eval()
            net.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=False)["weights"]
            )
            for k in panels:
                with torch.no_grad():
                    x = net.commands(commands[k]).double().numpy()
                a = center(x, 1)
                z = center(targets[k], 2)
                pred = a[:, None] @ (np.linalg.pinv(a)[:, None] @ z)
                err = z - pred
                np.testing.assert_allclose(
                    a[:, None].transpose(0, 1, 3, 2) @ err, 0, atol=1e-8
                )
                out[f"{s}_{key}_{k}"] = np.stack(
                    [
                        v.mean((1, 2, 3))
                        for v in [z * z, center(z, 1) ** 2, err**2, center(err, 1) ** 2]
                    ],
                    1,
                )
    np.savez_compressed(J / "subspace.npz", **out)
    print(len(out), "audited subspaces")


if __name__ == "__main__":
    main()
