"""Frozen menu analysis. All scores are computed without outcome inputs."""

from .branch import *
from .layers import layers


def batch_read(numbers):
    p = [B / f"root{i}.npz" for i in numbers]
    while not all(x.exists() for x in p):
        time.sleep(1)
    data = [np.load(f) for f in p]

    def cat(k):
        return np.concatenate([a[k] for a in data])

    xs = cat("init")
    goals = np.concatenate([np.repeat(a["aim"][None], len(a["x"]), 0) for a in data])
    u = ((cat("commands") - data[0]["mean"]) / data[0]["std"]).astype("f")
    return xs, goals, torch.tensor(u.reshape(-1, 16, 5, 10), device="cuda"), data


def control(m, z, g, cmd, W, U, rng):
    # Replace only a fitted subspace in whitened coordinates by its twin.
    delta = (z.flip(1) - z) @ W
    change = delta @ U @ U.T
    inv = torch.linalg.inv(W)
    R = torch.randn(change.shape, device="cuda", generator=rng)
    random = R / R.norm(dim=-1, keepdim=True) * change.norm(dim=-1, keepdim=True)
    out = []
    for v in (change, random):
        q = (z + v @ inv).flatten(0, 1)
        out.append((rollout(m, q, cmd)[:, :, -1] - g[:, None]).square().sum(-1))
    return torch.stack(out, -1)


@torch.no_grad()
def main(j):
    receive(f"choice_tap{j}")
    s = 9501 + j
    m = model(981).eval()
    rng = torch.Generator(device="cuda").manual_seed(986001)
    for start in range(0, 256, 16):
        numbers = [
            k for t in range(start, start + 16) for k in (t, t + 256) if k % 3 == j
        ]
        path = B / f"tap{j}_{start}.npz"
        xs, goals, cmd, data = batch_read(numbers)
        ids = np.array([int(a["i"]) for a in data for _ in a["x"]])
        out = dict(ids=ids)
        for k in [0, 2, 5, 10, 20, 40, 60, 80, 100]:
            m.load_state_dict(
                torch.load(
                    T / f"models/{s}_host_normal/m{k}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            v = layers(m, pix(torch.tensor(np.concatenate([xs, goals]), device="cuda")))
            z, g = v["code"].chunk(2)
            pred = rollout(m, z, cmd)
            out[f"cost{k}"] = (
                (pred[:, :, -1] - g[:, None]).square().sum(-1).cpu().numpy()
            )
            dec = np.load(B / f"decoder{s}_{k}.npz")
            out[f"decoded{k}"] = pred[:, :, ::1].cpu().numpy() @ dec["D"] + dec["c"]
            if k != 100:
                continue
            for key in ["code", "enc", "cls6", "pool6", "cls9"]:
                out[key], out[key + "goal"] = (
                    v[key].cpu().numpy().reshape(2, len(z), 192)
                )
            ix = ids >= 256
            W = torch.tensor(dec["W"], device="cuda", dtype=torch.float)
            for key in ["obj", "arm"]:
                U = torch.tensor(dec[key], device="cuda", dtype=torch.float)
                out[key] = (
                    control(m, z[ix].view(-1, 2, 192), g[ix], cmd[ix], W, U, rng)
                    .cpu()
                    .numpy()
                )
            out["wronggoal"] = (
                (pred[:, :, -1] - g.roll(2, 0)[:, None]).square().sum(-1).cpu().numpy()
            )
            ends = np.concatenate([a["images"] for a in data])
            vals = [
                layers(m, pix(torch.tensor(t, device="cuda")))
                for t in np.array_split(ends, 4)
            ]
            for key in ["code", "enc", "cls6", "pool6", "cls9"]:
                out[key + "end"] = (
                    torch.cat([a[key] for a in vals])
                    .reshape(len(z), 16, 192)
                    .cpu()
                    .numpy()
                )
        np.savez(path, **out)
        print(s, start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
