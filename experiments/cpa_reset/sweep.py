"""Stationary Gaussian one-step interventions. X and Y are rows."""

import torch, sys, itertools, math, csv
from .cache import T


def run():
    torch.manual_seed(9510)
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.float64)
    grid = list(
        itertools.product([0, 0.25, 0.5, 0.75, 1], [0, 0.01, 0.2, 0.5, 0.8, 0.99])
    )
    N = 8192
    rows = []
    for case in [
        "anchor",
        "equal",
        "weaker",
        "near",
        "far",
        "rare",
        "hidden",
        "shortcut",
        "camera",
        "noncommute",
        "rotation",
    ]:
        i, o = {"equal": (0.5, 0.5), "weaker": (0.64, 0.36)}.get(case, (0.36, 0.64))
        c = {"near": 0.2, "far": -0.2}.get(case, 0.0)
        a = (torch.randint(2, (20, N)) * 2 - 1).double()
        x = torch.randn(20, N, 2)
        eps = torch.randn_like(x)
        u = torch.diag(torch.tensor([math.sqrt(i), math.sqrt(o) * c]))
        v = torch.diag(torch.tensor([0.0, math.sqrt(o * (1 - c * c))]))
        if case == "noncommute":
            v[0, 1] = 0.23
        if case == "rotation":
            u = torch.eye(2) * 0.6
            v = torch.tensor([[0.0, 0.65], [-0.65, 0.0]])
        effect = a
        if case == "rare":
            effect = a * (torch.rand_like(a) < 0.05)
        if case == "hidden":
            effect = a * (2 * torch.randint_like(a, 2) - 1)
        op = u + effect[..., None, None] * v
        cov = torch.eye(2) - op.transpose(-1, -2) @ op
        if case == "shortcut":
            cov[..., 0, 0] -= 0.25
        y = (
            (x[..., None, :] @ op)
            + (eps[..., None, :] @ torch.linalg.cholesky(cov).transpose(-1, -2))
        ).squeeze(-2)
        if case == "shortcut":
            y[:, :, 0] += 0.5 * a
        if case == "camera":
            x[:, :, 1] = (x[:, :, 1] + torch.randn_like(a)) / math.sqrt(2)
            y[:, :, 1] = (y[:, :, 1] + torch.randn_like(a)) / math.sqrt(2)

        def moment(l, h):
            return torch.stack(
                [
                    x[:, l:h].mT @ y[:, l:h],
                    x[:, l:h].mT @ (a[:, l:h, None] * y[:, l:h]),
                ],
                1,
            ) / (h - l)

        M = moment(0, N)
        B = 0.5 * (M @ M.mT + M.mT @ M).sum(1)
        bias = M.square().sum((1, 2, 3)) - (moment(0, N // 2) * moment(N // 2, N)).sum(
            (1, 2, 3)
        )
        beta, p = torch.tensor(grid).T
        angle = p.sqrt().asin().expand(20, -1).clone()

        # Precompute constant, cos(2 theta) and sin(2 theta) coefficients.
        def coef(m):
            return (
                (m[..., 0, 0] + m[..., 1, 1]) / 2,
                (m[..., 0, 0] - m[..., 1, 1]) / 2,
                (m[..., 0, 1] + m[..., 1, 0]) / 2,
            )

        def response(m, t):
            b, d, e = coef(m)
            C = (2 * t).cos().unsqueeze(1)
            S = (2 * t).sin().unsqueeze(1)
            return b[..., None] + d[..., None] * C + e[..., None] * S, 2 * (
                e[..., None] * C - d[..., None] * S
            )

        def value(t):
            r, _ = response(M, t)
            return (1 - beta) * r.square().sum(1) + beta * response(B[:, None], t)[0][
                :, 0
            ]

        h = 0.001
        curvature = (value(angle + h) + value(angle - h) - 2 * value(angle)) / h**2
        fd = (value(angle + h) - value(angle - h)) / (2 * h)
        for alg in ["profile", "joint"]:
            t = angle.clone()
            w = torch.zeros((20, 2, len(grid)))
            hit = torch.full_like(t, -1.0)
            for k in range(401):
                r, g = response(M, t)
                if alg == "profile":
                    w = r
                grad = (
                    2 * (1 - beta) * (w * g).sum(1)
                    + beta * response(B[:, None], t)[1][:, 0]
                )
                if not k:
                    initial = grad
                hit = torch.where((hit < 0) & (t.sin().square() >= 0.9), k, hit)
                if k == 400:
                    break
                t = t + 0.04 * grad
                if alg == "joint":
                    w = w + 0.2 * (r - w)
            final = t.sin().square()
            gain = math.sqrt(o * (1 - c * c))
            if case == "rare":
                gain *= 0.05
            if case == "hidden":
                gain = 0
            if case == "camera":
                gain *= 0.5
            delta = o * c * c + gain**2 - i
            D = delta + 2 * i - 2 * math.sqrt(i * o) * c
            theory = delta - (1 - beta) * D * (1 - 2 * p)
            regret = (
                (math.asin(0.8) - (0.8 * final.sqrt()).asin()) / math.pi
                if case == "anchor"
                else torch.full_like(final, float("nan"))
            )
            data = torch.stack(
                [
                    initial,
                    fd,
                    curvature,
                    final,
                    hit,
                    regret,
                    bias[:, None].expand_as(final),
                    theory.expand_as(final),
                ],
                -1,
            ).tolist()
            for seed, block in enumerate(data):
                for (b, p0), out in zip(grid, block):
                    rows.append([case, alg, seed, b, p0, *out])
        print(case, len(rows))
    with (T / "sweep.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            "case alg seed beta p0 grad fd curvature final hit regret bias diagonal_prediction".split()
        )
        w.writerows(rows)


if __name__ == "__main__":
    run()
