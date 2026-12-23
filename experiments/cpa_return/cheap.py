from .collect import *
from .risk import *
from torch import nn


def dataset():
    out = []
    for name, start, n in [
        ("fit", 95000, 512),
        ("pilot", 94000, 256),
        ("fresh", 96000, 256),
    ]:
        for i in range(start, start + n):
            f = np.load(D / f"{name}_{i}.npz")
            img = np.load(R / f"frames_{name}_{i}.npz")["x"]
            out.append(
                (
                    f["embedding"],
                    img.reshape(3, 16, 14, 16, 14, 3).mean((2, 4)),
                    f["actions"],
                    f["hit"].any(-1),
                )
            )
    np.savez(
        T / "old.npz", **dict(zip(["z", "img", "a", "q"], map(np.stack, zip(*out))))
    )


def train(mode, seed, features, u, q):
    # Same visual+action interaction architecture and draws
    torch.manual_seed(seed)

    def normal(x):
        return ((x - x[:512].mean(0)) / x[:512].std(0).clamp_min(0.03)).clamp(-4, 4)

    x = normal(features)
    phi = nn.Sequential(nn.Linear(x.shape[-1], 64), nn.GELU(), nn.Linear(64, 32)).cuda()
    act = nn.Sequential(nn.Linear(u.shape[-1], 64), nn.GELU(), nn.Linear(64, 32)).cuda()
    opt = torch.optim.AdamW([*phi.parameters(), *act.parameters()], lr=0.002)
    lam = 1.0
    for i in range(193):
        idx = torch.randint(512, (64,), device="cuda") if i < 192 else slice(512, None)
        s = phi(x[idx]) @ act(u[idx]).transpose(1, 2) / 5.66
        if i == 192:
            return s.detach()
        l = losses(s, q[idx])
        if mode == "cpa":
            loss = l["common"].mean() + lam * l["interaction"].mean()
            lam = (lam + 0.02 * (l["interaction"].mean().detach() - 0.6)).clamp(0, 4)
        else:
            loss = l[mode].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def run(g):
    device("old" + str(g))
    while not (T / "old.npz").is_file():
        time.sleep(1)
    f = np.load(T / "old.npz")
    data = lambda k: torch.tensor(f[k], dtype=torch.float32, device="cuda")
    q = data("q")
    u = data("a").flatten(2) / 0.2
    z = data("z")
    rgb = data("img").flatten(2) / 255

    def join(x):
        return torch.cat([x[:, :2], x[:, 2:].expand(-1, 2, -1)], -1)

    rep = [
        torch.ones(len(z), 2, 4, device="cuda"),
        join(z),
        join(rgb),
        join(torch.cat([z, rgb], -1)),
    ]
    res = {}
    for j, k in enumerate(["action", "latent", "pixels", "combined"]):
        if j % 2 != g:
            continue
        for mode in ["mse", "rank", "worst", "common", "cpa"]:
            scores = torch.stack(
                [train(mode, s, rep[j], u, q) for s in [3072, 3073, 3074]]
            )
            res[k + "_" + mode] = scores.cpu().numpy()
            print(k, mode, flush=True)
    np.savez_compressed(T / f"cheap{g}.npz", q=q[512:].cpu().numpy(), **res)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        dataset()
    else:
        run(int(sys.argv[1]))
