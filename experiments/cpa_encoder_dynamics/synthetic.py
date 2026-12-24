"""Controlled last-layer recovery with known quadratic lift and matched sensor noise."""

from .common import *
from .math_check import table
from experiments.linear_dynamics.env import generate
from mh_peira_svreg.mh_peira import direct_mh_peira_energy
from itertools import product


def run(g):
    setup(f"synth{g}")
    out = []
    for rate, radius in [("rare", 0.35), ("frequent", 0.9)]:
        states = []
        mix = []
        seeds = list(range(g, 20, 2))
        for i in seeds:
            data = generate(87540 + i, 64, 65, radius=radius)
            states.append(data["states"][:, :64])
            mix.append(data["mixing"])
        torch.manual_seed(753 + g)

        def t(x):
            return torch.as_tensor(np.asarray(x), device="cuda", dtype=torch.float32)

        M = t(mix)
        S = t(states).reshape(len(seeds), -1, 8)
        # Swap only object position between independent episodes
        V = S.clone()
        V[:, :, 2:4] = S.view(len(M), 4, 1024, 8).roll(512, 2).reshape_as(S)[:, :, 2:4]
        eps = torch.randn((len(M), 4096, 32), device="cuda") * 0.05

        def lift(s, absent):
            x = s.clone()
            if absent:
                x[:, :, 2:4] = 0
            h = (x @ M.transpose(1, 2) + eps) @ M
            r = (h[:, :, :2] - h[:, :, 2:4]).square().sum(-1, keepdim=True)
            return torch.cat([h, torch.exp(-r / (radius**2))], -1)

        def contact(s):
            return ((s[:, :, :2] - s[:, :, 2:4]).norm(dim=-1) < radius).float()

        goal = torch.randn_like(S[:, :, 2:4])
        cmds = t(list(product([-0.6, 0.0, 0.6], repeat=2)))

        def error(o, h):
            return (
                (o[:, :, None] * 0.995 + h[:, :, None] * cmds * 0.35 - goal[:, :, None])
                ** 2
            ).sum(-1)

        true = error(S[:, :, 2:4], contact(S)[:, :, None])
        Y = torch.cat([S[:, :, :4], contact(S)[:, :, None]], 2)
        # two independent random command contrasts of y=.995 o + .35 c a
        c = contact(V) - contact(S)

        def bank():
            a = torch.randn((*c.shape, 16, 2), device="cuda")
            return c * a.var(2).mean(-1)

        y = bank()
        y2 = bank()
        for k in (3, 4, 6):
            methods = [
                "H1",
                "fixed",
                "learn",
                "project",
                "replay",
                "random",
                "corrupt",
                "conflict",
                "direct",
                "zerohead",
            ]
            configs = list(product(["lost", "partial", "absent"], methods))
            batch = len(configs) * len(seeds)

            def repeat(a):
                return a.repeat(len(configs), *([1] * (a.ndim - 1)))

            def mask(names):
                return t([int(m in names) for l, m in configs]).repeat_interleave(
                    len(M)
                )[:, None]

            def features(s):
                a, b = lift(s, False), lift(s, True)
                return torch.cat([b if l == "absent" else a for l, m in configs])

            X = features(S)
            Dlt = features(V) - X
            q = torch.zeros((len(M), 9, k), device="cuda")
            q[:, 0, 0] = q[:, 1, 1] = 1
            for j in range(2, k):
                q[:, j + 2, j] = 0.3
            pre = q.clone()
            pre[:, 8, 2] = 1
            pre[:, 2, 2] = 0.7
            pre[:, 3, min(k - 1, 3)] = 0.7
            w = torch.cat(
                [q + 0.12 * (pre - q) if l == "partial" else q for l, m in configs]
            )
            w[:, :, 2:] += (
                mask(["random"])[:, :, None] * torch.randn_like(w[:, :, 2:]) * 0.13
            )
            a = (1.0 - mask(["zerohead"])).requires_grad_()
            w.requires_grad_()
            adjusted = mask(
                ["fixed", "project", "learn", "conflict", "corrupt", "zerohead"]
            )
            stage = mask(["learn", "zerohead"])
            P = torch.ones_like(w)
            P[:, :, :2] *= mask(["fixed", "H1", "random"])[:, :, None]
            P[:, :, 2] *= 1 - mask(["conflict"])
            target = repeat(y) * (1 - 2 * mask(["corrupt"]))
            R = repeat(pre)
            diag = {}

            def verify(z, prefix):
                def read(x):
                    x = torch.cat([x, torch.ones_like(x[:, :, :1])], -1)
                    u = x[:, 2048:3072]
                    v = u.transpose(1, 2)
                    W = torch.linalg.solve(
                        v @ u + 0.01 * torch.eye(k + 1, device="cuda"),
                        v @ repeat(Y[:, 2048:3072]),
                    )
                    return x[:, 3072:] @ W

                p = read(z)
                truth = repeat(Y[:, 3072:])
                for name, i in [("arm", 0), ("object", 2)]:
                    val = truth[:, :, i : i + 2]
                    diag[prefix + name] = 1 - ((p[:, :, i : i + 2] - val) ** 2).mean(
                        (1, 2)
                    ) / val.var(1).mean(1)
                o, h = p[:, :, : 2 + 2][:, :, 2:4], p[:, :, 4:].clamp(0, 1)
                est = (
                    (
                        o[:, :, None] * 0.995
                        + h[:, :, None] * cmds * 0.35
                        - repeat(goal[:, 3072:, None])
                    )
                    .square()
                    .sum(-1)
                )
                cost = repeat(true[:, 3072:])
                diag[prefix + "regret"] = (
                    cost.gather(-1, est.argmin(-1, keepdim=True)).squeeze(-1)
                    - cost.min(-1).values
                ).mean(1)
                diag[prefix + "cpa"] = (
                    ((Dlt[:, 3072:] @ w)[:, :, 2] - repeat(c[:, 3072:]))
                    .square()
                    .mean(1)
                )

            with torch.no_grad():
                verify(X @ w, "prior_")

            def cpa(idx, u):
                return 0.5 * (((Dlt[:, idx] @ w)[:, :, 2] * a - u) ** 2).mean(1)

            i = slice(0, 512)
            j = slice(512, 1024)
            l = slice(3072, None)
            ga = torch.autograd.grad(cpa(i, target[:, i]).sum(), w)[0] * P
            gb = torch.autograd.grad(cpa(j, repeat(y2[:, j])).sum(), w)[0] * P
            with torch.no_grad():
                diag["dot"] = (ga * gb).sum((1, 2))
                prior = cpa(l, repeat(c[:, l]))
                w0 = w.clone()
                w.sub_(0.05 * ga)
                diag["drop"] = prior - cpa(l, repeat(c[:, l]))
                w.copy_(w0)
            for it in range(160):
                idx = torch.randint(0, 32, (4,), device="cuda")[
                    :, None
                ] * 64 + torch.arange(64, device="cuda")
                xx = X[:, idx.flatten()]
                z = xx @ w
                base = (
                    direct_mh_peira_energy(z.reshape(batch, 4, 64, k), horizons=(1,))
                    * 0.002
                )
                dz = Dlt[:, idx.flatten()]
                loss = (
                    cpa(idx.flatten(), target[:, idx.flatten()]) * adjusted[:, 0]
                    + mask(["replay"])[:, 0] * 0.5 * (z - xx @ R).square().mean((1, 2))
                    + mask(["direct"])[:, 0]
                    * 0.5
                    * ((dz @ w)[:, :, 2] - dz[:, :, 2]).square().mean(1)
                )
                dw = torch.autograd.grad(base.sum(), w, retain_graph=True)[0]
                cw, ca = torch.autograd.grad(loss.sum(), [w, a])
                with torch.no_grad():
                    w.sub_(0.05 * (dw + P * cw))
                    a.sub_(0.05 * ca * stage)
            with torch.no_grad():
                verify(X @ w, "")
            vals = {k: v.cpu().tolist() for k, v in diag.items()}
            for j, ((case, method), seed) in enumerate(product(configs, seeds)):
                out.append(
                    dict(
                        seed=seed,
                        rate=rate,
                        contact=contact(S)[j % len(M)].mean().item(),
                        k=k,
                        case=case,
                        method=method,
                        **{k: v[j] for k, v in vals.items()},
                    )
                )
            table(f"synthetic{g}", out)
            print(k, rate, len(out), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
