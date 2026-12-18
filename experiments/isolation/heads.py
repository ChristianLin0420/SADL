from .identify import E, SEEDS, OLD
from experiments.preservation.bank import receipt
from experiments.use.env import sample
from mh_peira_svreg.displacement import Heads, losses, components, expected
import torch, numpy as np, pandas as pd, json, time, sys


def job(stage):
    if stage == "archive":
        return (
            list(SEEDS),
            OLD / "models/scarce_11200_dev",
            ["H1", "C00", "H10", "C10"],
            np.load(OLD / "scarce_11200.npz")["radius"],
            np.load(E / "scarce.npz"),
        )
    raise ValueError("Only the archived comparison was authorized by the screen")


def material(s, r, o, n, U):
    d = sample(s, "scarce", r, o, n)
    x = d["observations"].astype(float)
    ix = np.arange(0, 128, 8)
    a = d["actions"][:, ix[:, None] + np.arange(5)]
    v = (x[:, ix + 5] - x[:, ix]) @ U
    return (
        x[:, ix].reshape(-1, 32),
        a.reshape(-1, 10),
        v.reshape(-1, 2),
        d["contacts"][:, ix].flatten(),
    )


def fit(stage):
    dev = receipt()
    tic = time.time()
    assert json.loads((E / "gate.json").read_text())["identification"]["passed"]
    seeds, folder, names, radii, bases = job(stage)
    out = E / stage
    out.mkdir(exist_ok=True)
    tab = []
    trainlog = []
    n = len(names)

    def tensor(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    for i, s in enumerate(seeds):
        U = bases["quiet256"][i]
        enc = tensor(
            np.stack([np.load(folder / (m + ".npz"))["encoder"][i].T for m in names])
        )

        def data(o, k):
            x, a, y, c = material(s, radii[i], o, k, U)
            h = tensor(x) @ enc
            z = torch.cat([h, tensor(a)[None].expand(n, -1, -1)], -1)
            return z, tensor(y)[None].expand(n, -1, -1), c

        X, Y, _ = data(161, 512)
        center = X.mean(1, keepdim=True)
        scale = X.std(1, keepdim=True).clamp_min(0.001)
        X = (X - center) / scale
        net = Heads(enc.shape[-1], n, s + 88880, "cuda")
        opt = torch.optim.Adam(net.parameters(), lr=0.003)
        gen = torch.Generator(device="cuda").manual_seed(s + 99550)
        ix = torch.randint(X.size(1), (400, 256), device="cuda", generator=gen)
        for step, j in enumerate(ix):
            pred = net(X[:, j])
            loss = losses(pred, Y[:, j]).mean(1)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
            if (step + 1) % 50 == 0:
                for b, a in enumerate(loss.detach().cpu().numpy()):
                    trainlog.append(
                        dict(
                            seed=s,
                            model=names[b % n],
                            head=["point", "gauss", "mix"][b // n],
                            step=step + 1,
                            loss=a,
                        )
                    )
        with torch.no_grad():
            x, y, c = data(162, 128)
            pred = net((x - center) / scale)
            loss = losses(pred, y)
            assert torch.isfinite(loss).all()
            m, sd, p = components(pred)
            mean = m[..., 0, :].clone()
            mean[2 * n :] = (m[2 * n :] * p[2 * n :].exp().unsqueeze(-1)).sum(2)
            error = (mean - y.repeat(3, 1, 1)).norm(dim=-1).cpu().numpy()
            for b in range(n * 3):
                tab.append(
                    dict(
                        seed=s,
                        model=names[b % n],
                        head=["point", "gauss", "mix"][b // n],
                        risk=loss[b].mean().item(),
                        error=error[b].mean(),
                        contact=error[b, c].mean(),
                        free=error[b, ~c].mean(),
                    )
                )
            rng = torch.randn((16, 2), generator=gen, device="cuda")
            eps = torch.cat([rng, -rng])
            np.savez_compressed(
                out / f"{s}.npz",
                center=center.cpu().numpy(),
                scale=scale.cpu().numpy(),
                eps=eps.cpu().numpy(),
                **{k: v.cpu().numpy() for k, v in net.state_dict().items()},
            )
        print(stage, s, round(time.time() - tic, 2), flush=True)
    pd.DataFrame(tab).to_csv(out / "forecast.csv", index=False)
    pd.DataFrame(trainlog).to_csv(out / "learning.csv", index=False)
    (out / "gpu.json").write_text(
        json.dumps(
            dict(
                device=dev,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                seconds=time.time() - tic,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    fit(sys.argv[1])
