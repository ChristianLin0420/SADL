"""No-search head. Fit one transform class from observation and original plan."""

from .fit import *
from .select import choose


def actor():
    return nn.Sequential(
        nn.Linear(192 * 2 + 768 * 2 + 50, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Linear(128, 8),
    )


def features(z, im, a):
    return torch.cat([z.flatten(1), (im.flatten(1) - 1) * 4, a.flatten(1) * 4], 1)


def generate(seed):
    device(f"direct{seed}")
    sets = data(seed)
    arm2 = json.loads((T / "select.json").read_text())["native"]["best"]
    for arm in dict.fromkeys(["cpa", arm2]):
        torch.manual_seed(seed)
        net = Net(arm).cuda().eval()
        net.load_state_dict(
            torch.load(T / "models" / f"{seed}_{arm}.pt", weights_only=True)
        )
        x = []
        ys = []
        with torch.no_grad():
            for i, D in enumerate(sets):
                z, im, a, p, t, y = batch(D, slice(None))
                s = net(z, im, a, p)[0]
                if i == 0:

                    def cut(arr):
                        return torch.stack([arr[::2, :8], arr[1::2, 8:]], 1).flatten(
                            0, 1
                        )

                    a = cut(a)
                    s = cut(s)
                x.append(features(z, im, a[:, 0]))
                ys.append(s.argmax(-1))
        h = actor().cuda()
        opt = torch.optim.AdamW(h.parameters(), lr=0.001)
        for _ in range(256):
            ii = [torch.randint(n, (48,), device="cuda") for n in [1024, 768]]
            l = sum(F.cross_entropy(h(x[j][r]), ys[j][r]) for j, r in enumerate(ii))
            opt.zero_grad()
            l.backward()
            opt.step()
        with torch.no_grad():
            out = [h(v).cpu().numpy() for v in x]
        torch.save(h.state_dict(), T / f"direct_{seed}_{arm}.pt")
        np.savez_compressed(
            T / f"direct_{seed}_{arm}.npz",
            paired=out[0][1024:],
            expert=out[1][768:],
            real=out[2],
        )
        print(seed, arm, np.bincount(out[2].argmax(1)), flush=True)


if __name__ == "__main__":
    generate(int(sys.argv[1]))
