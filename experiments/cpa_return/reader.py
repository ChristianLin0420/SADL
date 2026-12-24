"""Re-fit identical ordinal readers on archived changes of encoder, keeping returns fixed."""

from .cheap import train, device, load, T, R, code, np, torch, sys


@torch.no_grad()
def encode(s):
    m = load(s)
    imgs = np.stack(
        [
            np.load(T / "roots" / f"{i}.npz")["rgb"]
            for i in [*range(97000, 97768), *range(99000, 99256)]
        ]
    )
    for tag in ["start", "ordinary_96", "press_96", "ordinary_160", "press_160"]:
        if tag != "start":
            m.load_state_dict(
                torch.load(
                    R / f"exp{s}_{tag}.pt", map_location="cpu", weights_only=True
                )
            )
        z = torch.cat(
            [
                code(m, v.reshape(-1, 224, 224, 3)).reshape(-1, 3, 192)
                for v in np.array_split(imgs, 32)
            ]
        )
        yield tag, z


def run(s):
    device(f"reader{s}")

    def cat(k):
        return torch.tensor(
            np.concatenate([np.load(T / f"pair{i}.npz")[k] for i in (0, 1)]),
            device="cuda",
            dtype=torch.float32,
        )

    a = cat("a")[::2].flatten(2) / 0.2
    q = cat("y").reshape(-1, 2, 16)
    results = {}
    for tag, z in encode(s):
        x = torch.cat([z[:, :2], z[:, 2:].expand(-1, 2, -1)], -1)
        results[tag] = train("rank", s, x, a, q).cpu().numpy()
        results[tag + "z"] = z.cpu().numpy()
        print(tag, flush=True)
    np.savez_compressed(T / f"reader{s}.npz", **results)


if __name__ == "__main__":
    run(int(sys.argv[1]))
