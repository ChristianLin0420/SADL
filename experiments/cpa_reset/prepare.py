from .host import *
import torch.nn.functional as F


def shrink(x):
    return F.avg_pool2d(x.flatten(0, 1) if x.ndim == 5 else x, 7, 7).flatten(1)


def channel(a):
    b = a.reshape(*a.shape[:-1], 5, 2)
    return torch.cat([b.mean(-2), b[..., :2, :].mean(-2) - b[..., 3:, :].mean(-2)], -1)


def design(f, b):
    return torch.cat([f, b, torch.ones_like(b[..., :1])], -1)


def basis(x):
    mu = x.mean(0)
    x = x - mu
    s, v = torch.linalg.eigh(x.T @ x / len(x))
    s = s[-512:]
    ridge = 0.01 * s.mean()
    w = v[:, -512:] / (s + ridge).sqrt()
    print("basis", float(ridge), float(s[0]), float(s[-1]))
    return mu, w


def make():
    receive("prepare")
    d = Data()
    ix = np.random.default_rng(93052).choice(d.index, 32768, replace=False)
    x = torch.cat(
        [shrink(pix(torch.tensor(d.read(i), device="cuda"))) for i in np.split(ix, 128)]
    )
    mu, w = basis(x)
    f = (x - mu) @ w
    a = torch.tensor(
        (d.actions(ix) - mean) / std, device="cuda", dtype=torch.float
    ).view(len(ix), 9, 10)
    h = design(f, a[:, 0])
    q = channel(a[:, 1])
    folds = torch.tensor(d.ep[ix] % 5, device="cuda")
    r = torch.empty_like(q)
    coefs = []
    for i in range(5):
        keep = folds != i
        g = h[keep].double()
        b = torch.linalg.solve(
            g.T @ g + len(g) * 0.001 * torch.eye(g.size(1), device="cuda"),
            g.T @ q[keep].double(),
        ).float()
        coefs.append(b)
        r[~keep] = q[~keep] - h[~keep] @ b
    sigma = r.std(0)
    assert (sigma > 1e-5).all()
    print("OOF R2", 1 - (sigma / q.std(0)).square(), sigma)
    torch.save((mu, w, torch.stack(coefs), r.mean(0), sigma), T / "dict.pt")
    np.savez(T / "split.npz", train=d.train, probe=d.probe, val=d.val, pca=ix)


if __name__ == "__main__":
    make()
