"""Cache actual five-step teacher predictions on unique accessible actions."""

from .collect import *


def roll(m, z, a):
    n, k = a.shape[:2]
    u = ((a - a.new_tensor(mean)) / a.new_tensor(std)).reshape(n * k, 5, 10)
    h = z.reshape(-1, 1, 192)
    hist = torch.zeros_like(u[:, :1])
    for j in range(5):
        h, hist = m.rollout_one_step(h, u[:, j], hist, 3)
    return h[:, -1].reshape(n, k, 192)


def own(x, k):
    if k:
        return np.stack([x[::2, :15], x[1::2, 15:]], 1).reshape(16, 15, *x.shape[2:])
    return x


@torch.no_grad()
def run(j):
    mark("cache" + str(j))
    m = load()
    for it in range(2000):
        names = [
            f
            for f in sorted((T / "blocks").glob("*.npz"))
            if int(f.stem[2:]) % 2 == j and not (T / "cache" / f.name).exists()
        ]
        if not names:
            if len(list((T / "cache").glob("*.npz"))) == 480:
                return
            time.sleep(1)
            continue
        for f in names:
            k = int(f.stem[0])
            with np.load(f) as data:
                z = torch.tensor(data["z"], device="cuda")
                a = torch.tensor(own(data["a"], k), device="cuda")
                pred = roll(m, z[:, :1].expand(-1, 15, -1), a)
                out = {key: data[key] for key in ["ids", "x", "g", "z", "im"]}
                out.update(
                    a=a.cpu().numpy(),
                    y=own(data["hit"], k).any(-1),
                    t=own(data["target"], k),
                    p=pred.cpu().numpy(),
                )
            dest = T / "cache" / f.name
            with dest.with_suffix(".tmp").open("wb") as buf:
                np.savez(buf, **out)
            dest.with_suffix(".tmp").replace(dest)
            if int(f.stem[2:]) % 16 < 2:
                print(f.name, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
