"""Protected support functions, analytic limits and learned interaction controls."""

from .common import *
from experiments.cpa_capacity.cert import bounds
import itertools, csv


def run(g):
    setup(f"phase{g}")
    torch.set_default_dtype(torch.double)
    rows = []
    learn = []
    for seed in range(g, 20, 2):
        torch.manual_seed(seed + 2537)
        rand = lambda *s: torch.randn(*s, device="cuda")
        keys = list(
            itertools.product(
                [-1.0, -0.5, 0.0, 0.5, 0.9, 1.0],
                [-1.0, 1.0],
                [0.0, 0.5, 1.0],
                [0.0, 1.0],
                [0.025, 0.1, 0.25, 0.5, 1.0],
            )
        )
        rho, sign, free, obj, R = torch.tensor(keys, device="cuda").T
        n = len(rho)
        basis = torch.linalg.qr(rand(n, 8, 8)).Q
        C = basis[:, :, 0]
        v = free[:, None] * basis[:, :, 1] + (1 - free**2).sqrt()[:, None] * C
        q = torch.nn.functional.normalize(rand(n, 8), dim=1) * obj[:, None]
        V = v - C * (C * v).sum(1, keepdim=True)
        V[free == 0] = 0
        A = q[:, :, None] * V[:, None, :]
        p = torch.stack([rho, (1 - rho**2).sqrt()], 1)
        a = torch.cat([A[:, None], A[:, None], torch.zeros_like(A[:, None])], 1)
        b = sign[:, None, None, None] * torch.cat(
            [A[:, None], A[:, None] * p[:, :, None, None]], 1
        )
        mean = (a + b) / 2
        norm = mean.flatten(2).norm(dim=2)
        l = norm[:, 0]
        m = norm[:, 1:].norm(dim=1)
        w = mean.clone()
        w[:, 0] *= ((l >= m) * R / l.clamp_min(1.0e-12))[:, None, None]
        w[:, 1:] *= ((l < m) * R / m.clamp_min(1.0e-12))[:, None, None, None]
        got = torch.minimum((a * w).flatten(1).sum(1), (b * w).flatten(1).sum(1))
        exact = free * obj * R * torch.where(sign > 0, 1.0, ((1 - rho) / 2).sqrt())
        upper = R * torch.maximum(l, m)
        assert (got - exact).abs().max() < 1.0e-10 and (
            upper - got
        ).abs().max() < 1.0e-10
        assert torch.einsum("nkij,nj->nki", w, C).abs().max() < 1.0e-10
        assert (project(w, R) - w).abs().max() < 1.0e-10
        for k, x in zip(
            keys, torch.stack([R * l, exact, got, upper], 1).cpu().tolist()
        ):
            rows.append([seed] + list(k) + x)
        # Learned bilinear interactions. Pairs share context, opposite object signs.
        # Goal-dependent interaction has opposite sign in the two environments.
        for noise in [0.0, 0.2, 0.5]:
            N = 256
            ctx = torch.tensor([-1.0, 1.0], device="cuda").repeat(N // 2)
            psi = ctx[:, None]
            flip = torch.where(torch.rand(N, device="cuda") < noise, -1.0, 1.0)
            train = rand(N, 4)
            test = rand(N, 4) * 2
            for kind in ["global", "conditional", "shuffled", "erased", "id"]:
                feat = torch.cat([torch.ones_like(psi), psi], 1)
                if kind == "global":
                    feat[:, 1] = 0
                if kind == "erased":
                    feat *= 0
                if kind == "id":
                    feat[:, 1] = ctx
                if kind == "shuffled":
                    feat[:, 1] = ctx[torch.randperm(N)]
                x = train.clone()
                x[:, 0] = 1.0
                if kind == "erased":
                    x[:, 0] = 0
                f = (feat[:, :, None] * x[:, None, :]).flatten(1)
                y = ctx * flip
                coef = torch.linalg.solve(
                    f.T @ f + torch.eye(8, device="cuda") * 0.1, f.T @ y
                ).reshape(2, 4)
                coef = coef / coef.norm(dim=1).sum().clamp_min(1)
                x = test.clone()
                x[:, 0] = float(kind != "erased")
                tag = ctx if kind != "id" else -ctx
                if kind == "shuffled":
                    tag = ctx[torch.randperm(N)]
                d = (x @ coef[0] + tag * (x @ coef[1])) * ctx
                learn.append(
                    [
                        seed,
                        noise,
                        kind,
                        float((d > 0.2).double().mean()),
                        float(d.mean()),
                    ]
                )
    for name, h, v in [
        (
            "phase",
            "seed,rho,alignment,free,object,R,global,expected,achieved,dual",
            rows,
        ),
        ("learn", "seed,flip,mode,success,effect", learn),
    ]:
        with open(O / f"{name}{g}.csv", "w") as f:
            f.write(h + "\n")
            csv.writer(f, lineterminator="\n").writerows(v)
    print("verified", len(rows), len(learn))


if __name__ == "__main__":
    run(int(os.environ["CUDA_VISIBLE_DEVICES"]))
