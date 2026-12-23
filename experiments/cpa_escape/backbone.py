"""Fixed eta=1 attribution check with the earlier SVReg/H1 models, unchanged action banks."""

from .update import *
from . import cache

ranges = [(0, 0, 64), (1, 0, 64), (0, 128, 192), (1, 224, 288)]


def prep(j):
    mark(f"frame{j}")
    e = env()
    f, idx = source()
    for k, lo, hi in ranges:
        for i in range(lo + j, hi, 4):
            dest = T / "frames" / f"{k}_{i:03d}.npy"
            if dest.exists():
                continue
            raw = (
                paired(e, list(range(120000 + i * 8, 120008 + i * 8)))
                if k
                else native(f, idx[i * 16 : i * 16 + 16])
            )
            x, g, rgb, prev = raw
            np.testing.assert_allclose(
                thumb(rgb), np.load(T / "blocks" / f"{k}_{i:03d}.npz")["im"], atol=1e-6
            )
            with dest.with_suffix(".part").open("wb") as out:
                np.save(out, rgb)
            dest.with_suffix(".part").replace(dest)
        print(k, lo, hi, flush=True)


class Cost(nn.Module):
    def forward(self, z, im, a, p):
        return -(p - z[:, 1:]).square().mean(-1), None


def run(s, arm):
    tag = f"{s}_{arm}"
    mark("h" + tag)
    path = Path(f"../repo_sadl/runs/gate2af/{tag}/exports/pusht")
    m = (
        instantiate(json.loads((path / "config.json").read_text()))
        .eval()
        .cuda()
        .requires_grad_(False)
    )
    m.load_state_dict(
        torch.load(path / "weights_epoch_1.pt", map_location="cpu", weights_only=True)
    )
    stats = json.loads((path / "action_stats.json").read_text())
    cache.mean = np.array(stats["mean"], dtype="f")
    cache.std = np.array(stats["std"], dtype="f")
    stream = []
    for k, lo, hi in ranges:
        zs = []
        for i in range(lo, hi):
            f = T / "frames" / f"{k}_{i:03d}.npy"
            while not f.is_file():
                time.sleep(0.5)
            with torch.no_grad():
                zs.append(
                    code(m, np.load(f).reshape(-1, 224, 224, 3)).reshape(16, 2, -1)
                )
        stream.append(torch.cat(zs))
        print(k, lo, flush=True)
    for j in range(2):
        sets = []
        for z, (k, l, u) in zip(stream, ranges):
            d = data(k, l, u, j)
            d["z"] = z
            sets.append(d)
        train = combine(*sets[:2])
        test = combine(*sets[2:])
        net = Cost()
        b = bases(train)
        score, grad, x, scale, _ = derivative(m, net, train, b)
        G = moments((score, grad, x), train["y"], 1024)
        H, r = solve(G)
        U = atom(G[0] + G[1])[0]
        out = dict(y=cpu(test["y"]), payoff=payoff(G, H))
        for key, h in [("base", H * 0), ("cpa", H), ("ordinary", U)]:
            dx = earlier(test, b) @ tt(h).T @ b["N"].T
            out[key] = cpu(nonlinear(m, net, test, dx))
        np.savez_compressed(T / f"hist{tag}_{j}.npz", **out)
        print(j, r, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        prep(int(sys.argv[1]))
    else:
        run(int(sys.argv[1]), sys.argv[2])
