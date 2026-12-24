"""Train two-response frozen-code readers. The fifth controller is unseen until calibration."""

from .screen import *
import itertools
from .transition import sample, update, opt


def train(d, y, tr, te, key, seed):
    args = inputs(d, key)
    torch.manual_seed(seed)
    net = Net(args).cuda()
    o = opt(net)
    for _ in range(192):
        idx = sample(tr)
        s = net([v[idx] for v in args])
        err = s - y[idx]
        update(net, o, center(err).square().mean() + 0.1 * err.mean(1).square().mean())
    with torch.no_grad():
        return net([v[te] for v in args])


def run(worker, n, refresh=False):
    bank = "refresh" if refresh else "pilot"
    tag = "feedback" if refresh else "library"
    prefix = "fb" if refresh else "lib"
    mark(f"{tag}{worker}")
    d = blockdata()
    idx = lambda r: torch.cat([r, 1280 + torch.stack([2 * r, 2 * r + 1], 1).flatten()])
    ar = torch.arange(256, device="cuda")
    test = idx(ar[128:])
    tr = ar[:128]
    y = torch.zeros((len(d["y"]), 8, 5), device="cuda")
    for k in [0, 1]:
        h = np.concatenate(
            [np.load(T / f"{bank}/{k}_{b:03d}.npz")["h"] for b in range(16 * (k + 1))]
        )
        if k:
            h = np.stack([h[::2, :8], h[1::2, 8:]], 1).reshape(-1, 8, 6)
        target = torch.tensor(
            np.maximum(h[:, :, :1], h[:, :, 1:]) > 0, device="cuda"
        ).float()
        off = 1280 * k
        y[off : off + len(h)] = target
        assert torch.equal(target[:, :, 0], d["y"][off : off + len(h)])
    for seed in range(3072 + worker, 3078, n):
        t0 = time.time()
        B = torch.zeros_like(y[:, :, :1])
        for fold in range(5):
            a = tr if fold == 4 else tr[tr % 4 != fold]
            b = test if fold == 4 else idx(tr[tr % 4 == fold])
            B[b] = train(d, y[:, :, :1], a, b, "code", seed).mean(2, keepdim=True)
        out = {"y": y[test], "base": B[test], "te": test}
        for i, banks in enumerate(itertools.combinations_with_replacement(range(4), 2)):
            name = "".join(map(str, banks))
            v = y[:, :, list(banks)]
            out["direct" + name] = train(d, v, tr, test, "base", seed)
            out["cond" + name] = train(d, v - B, tr, test, "base", seed) + B[test]
        assert all(torch.isfinite(v).all() for v in out.values())
        np.savez_compressed(
            T / f"out/{prefix}{seed}.npz",
            **{k: v.cpu().numpy() for k, v in out.items()},
        )
        print(seed, time.time() - t0)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
