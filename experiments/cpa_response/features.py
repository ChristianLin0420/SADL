from .finish import *
from experiments.cpa_choice.layers import layers


def gpu(a):
    return torch.as_tensor(a, device="cuda", dtype=torch.float)


def inputs(m, x, u):
    v = layers(m, pix(torch.as_tensor(x, device="cuda")))
    z = v["code"]
    p = rollout(m, z, u)[:, :, [1, 3, 5]]
    return v, p


@torch.no_grad()
def extract(j):
    receive(f"response_feature{j}")
    m = model(10201).eval()
    setup(m, 9501 + j)
    q = read("n0.npz")
    mu = q["mean"]
    sd = q["std"]
    t = time.time()
    for tag, N in [("n", 1024), ("p", 1536)]:
        ids = np.arange(j, N, 3)
        if tag == "p":
            ids = ids[np.argsort(ids % 256)]
        for k, ix in enumerate(np.array_split(ids, (len(ids) + 5) // 6)):
            name = D / f"feat{tag}{j}_{k}.npz"
            if name.exists():
                continue
            a = [read(f"{tag}{i}.npz") for i in ix]
            n = len(a)
            r = 2 if tag == "p" else 1

            def stack(key):
                return np.stack([row[key] for row in a])

            def images(key):
                return stack(key).reshape(-1, 224, 224, 3)

            u = gpu(((stack("cmd") - mu) / sd).reshape(n, 16, 5, 10)).repeat_interleave(
                r, 0
            )
            v, p = inputs(m, images("init"), u)
            goal = encode(m, images("aim"))
            x = images("images")
            target = torch.cat(
                [encode(m, b) for b in np.array_split(x, (len(x) + 95) // 96)]
            ).reshape_as(p)
            val = dict(z=v["code"], enc=v["enc"], early=v["cls9"], p=p, y=target, u=u)
            data = {
                key: t.cpu().numpy().reshape(n, r, *t.shape[1:])
                for key, t in val.items()
            }
            save(
                name,
                ids=ix,
                g=goal.cpu().numpy(),
                state=stack("state").reshape(n, r, 16, 3, 7),
                contact=stack("contact").reshape(n, r, 16, 25),
                idx=stack("idx") if r == 1 else np.full(n, -1),
                hit=stack("hit").reshape(n, r, 16),
                **data,
            )
            if k % 5 == 0:
                print(tag, k, ix[0], time.time() - t)


if __name__ == "__main__":
    extract(int(sys.argv[1]))
