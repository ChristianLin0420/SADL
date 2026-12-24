"""Fully crossed test with known action effects and a specified encoder ablation."""

from .collect import *
from .risk import *
import csv

cases = [
    "linear",
    "contact",
    "shared",
    "multiple",
    "distractor",
    "history",
    "hidden",
    "four",
]
methods = ["mse", "rank", "worst", "common", "cpa", "frozen", "shuffle"]


def sample(case, width, g):
    n = 768
    m = 4 if case == "four" else 2
    r = lambda *sz: torch.randn(*sz, generator=g, device="cuda")
    # Same incumbent, goal and nuisance within a pair.
    arm = r(n, 1, 1).expand(n, m, 1)
    obj = (
        r(n, 1, 1).expand(n, m, 1)
        + torch.linspace(-1, 1, m, device="cuda")[None, :, None] * 0.8
    )
    goal = r(n, 1, 1).expand(n, m, 1) * 0.6
    actions = torch.linspace(-1, 1, 9, device="cuda")
    if case == "contact":
        response = obj + 0.95 * actions * ((obj - arm).abs() < 1.1)
    elif case == "shared":
        response = arm * 0.6 + actions
    else:
        response = obj + 0.85 * actions
    if case == "multiple":
        q = ((response - goal).abs() < 0.62).float()
    else:
        q = torch.exp(-2 * (response - goal).square())
    noise = r(n, m, 5) * (0.9 if case == "distractor" else 0.08)
    obs = torch.cat([arm, goal, noise], -1)
    x = torch.cat(
        [
            obs,
            torch.zeros_like(obj) if case in ["history", "hidden"] else obj,
            obj if case == "history" else torch.zeros_like(obj),
        ],
        -1,
    )
    # The imposed frozen control cannot use object inputs. This is not a temporal loss experiment.
    return x, q, obj, arm


def run(case, width):
    g = torch.Generator(device="cuda").manual_seed(7863 + cases.index(case))
    x, q, obj, arm = sample(case, width, g)
    n, m, k = x.shape
    seeds = 8
    count = seeds * len(methods)
    torch.manual_seed(6734 + width)

    def p(*size):
        return torch.nn.Parameter(
            torch.randn(seeds, *size, device="cuda").repeat(len(methods), 1, 1) * 0.17
        )

    enc = p(k, width)
    w = p(width, 32)
    v = p(32, 9)
    opt = torch.optim.Adam([enc, w, v], lr=0.018)
    mask = torch.ones_like(enc)
    mask[5 * seeds : 6 * seeds, -2:] = 0
    lam = torch.ones(seeds, device="cuda")
    for step in range(240):
        idx = torch.randint(512, (48,), device="cuda", generator=g)
        out = (torch.tanh((x[idx].reshape(-1, k) @ (enc * mask)) @ w) @ v).reshape(
            count, 48, m, 9
        )
        targets = q[idx].expand(count, -1, -1, -1).clone()
        targets[-seeds:] = targets[-seeds:].roll(1, 2)
        l = losses(out.flatten(0, 1), targets.flatten(0, 1))
        f = {k: t.reshape(len(methods), seeds, 48).mean(-1) for k, t in l.items()}
        L = []
        for j, key in enumerate(methods):
            if j < 4:
                L.append(f[key][j])
            else:
                L.append(f["common"][j] + lam * f["interaction"][j])
        lam = (lam + 0.03 * (f["interaction"][4].detach() - 0.15)).clamp(0, 5)
        opt.zero_grad()
        torch.stack(L).sum().backward()
        opt.step()
    with torch.no_grad():
        h = x.reshape(-1, k) @ (enc * mask)
        pred = (torch.tanh(h @ w) @ v).reshape(count, n, m, 9)
        Y = torch.cat([obj, arm], -1).reshape(-1, 2)
        z = h[:, : 512 * m]
        W = torch.linalg.solve(
            z.mT @ z + 0.001 * torch.eye(width, device="cuda"), z.mT @ Y[: 512 * m]
        )
        r2 = 1 - (h[:, 512 * m :] @ W - Y[512 * m :]).square().mean(1) / Y[
            512 * m :
        ].var(0)
        for j, out in enumerate(pred):
            d = metrics(out[512:], q[512:])
            yield dict(
                case=case,
                width=width,
                seed=j % seeds,
                method=methods[j // seeds],
                object_r2=float(r2[j, 0]),
                arm_r2=float(r2[j, 1]),
                **{k: float(t) for k, t in d.items()},
            )


if __name__ == "__main__":
    g = int(sys.argv[1])
    device("synthetic" + str(g))
    rows = []
    for case in cases[g::2]:
        for width in [2, 8]:
            rows.extend(run(case, width))
            print(case, width, flush=True)
            with open(T / f"synthetic{g}.csv", "w") as f:
                w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
