"""Frozen rollout features for scoring. Real endpoints enter only auxiliary labels."""

from .native import *


@torch.no_grad()
def predict(m, z, a):
    b, k = a.shape[:2]
    u = torch.tensor((a - mean) / std, dtype=torch.float32, device="cuda").reshape(
        b * k, 5, 10
    )
    h = torch.tensor(z[:, 0], device="cuda").repeat_interleave(k, 0)[:, None]
    hist = torch.zeros_like(u[:, :1])
    for j in range(5):
        h, hist = m.rollout_one_step(h, u[:, j], hist, 3)
    return h[:, -1].reshape(b, k, 192).cpu().numpy()


def thumb(rgb):
    return (
        rgb.reshape(-1, 2, 16, 14, 16, 14, 3)
        .mean((3, 5), dtype="f")
        .reshape(-1, 2, 768)
        / 255
    )


@torch.no_grad()
def paired(worker):
    device(f"cache{worker}")
    m = load()
    data = []
    for index in range(worker * 512, (worker + 1) * 512, 16):
        files = [
            np.load(T / "roots" / f"{97000+j if j<768 else 99000+j-768}.npz")
            for j in range(index, index + 16)
        ]
        v = lambda k: np.stack([f[k] for f in files])

        def pair(x):
            return np.stack([x[:, [0, 2]], x[:, [1, 2]]], 1).reshape(
                32, 2, *x.shape[2:]
            )

        z = pair(v("z"))
        im = thumb(pair(v("rgb")))
        a = v("a").repeat(2, 0)
        y = v("hit").any(-1).reshape(32, 16)
        t = v("t").reshape(32, 16, -1)
        data.append((z, im, a, y, t, predict(m, z, a)))
        if index % 128 == 0:
            print(index, flush=True)
    np.savez(
        T / f"pair{worker}.npz",
        **dict(
            zip(("z", "im", "a", "y", "t", "pred"), map(np.concatenate, zip(*data)))
        ),
    )


@torch.no_grad()
def real(s, expert):
    device(("extra" if expert else "real") + str(s))
    m = load(s)
    if expert:
        f = np.load("runs/visual/data.npz")
        states = f["state"][:1024]
        prev = f["a"][:1024, 0]
        rgb = np.load("runs/visual/frames.npy", mmap_mode="r")[:1024][:, [1, 6]]
        es = [PushT() for _ in range(128)]
        rec = []
        for j in range(0, 1024, 16):
            z = code(m, rgb[j : j + 16].reshape(-1, 224, 224, 3)).reshape(16, 2, 192)
            a = alternatives(plan(m, z[:, 0], z[:, 1], prev[j : j + 16]))
            u = a.reshape(-1, 25, 2)
            for k, b in enumerate(es):
                setup(b, states[j + k // 8, 1], states[j + k // 8, 6])
            h1, st = zip(*(play(b, v) for b, v in zip(es, u)))
            t = code(m, np.stack([b.render() for b in es]))
            a2 = plan(m, t, z[:, 1].repeat_interleave(8, 0), u[:, -5:])
            h2, st2 = zip(*(play(b, v) for b, v in zip(es, a2)))
            rec.append(
                (
                    z.cpu().numpy(),
                    a,
                    t.cpu().numpy().reshape(16, 8, -1),
                    np.array(h1).reshape(16, 8) + np.array(h2).reshape(16, 8) > 0,
                )
            )
            if j % 128 == 0:
                print(j, flush=True)
        z, a, t, y = map(np.concatenate, zip(*rec))
    else:
        while not (T / f"native{s}.npz").exists():
            time.sleep(2)
        f = np.load(T / f"native{s}.npz")
        z, a, t, y = [f[k] for k in ["z", "a", "t", "hit"]]
        rgb = np.load(T / "starts.npz")["rgb"]
    pred = np.concatenate(
        [predict(m, z[j : j + 32], a[j : j + 32]) for j in range(0, len(z), 32)]
    )
    np.savez(
        T / (("extra" if expert else "real") + str(s) + ".npz"),
        z=z,
        im=thumb(rgb),
        a=a,
        t=t,
        y=y,
        pred=pred,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        paired(int(sys.argv[1]))
    else:
        real(*map(int, sys.argv[1:]))
