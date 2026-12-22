"""Paired nonlinear contact with stochastic observations and held-out dynamics."""

from .common import *
import csv


def bank(n, shift, reps):
    rand = lambda *s: torch.rand(*s, device="cuda")
    arm = rand(n, 1, 1) * 0.8 - 0.4
    offsets = torch.tensor([-0.18, 0.18], device="cuda")[None, :, None]
    x = arm + offsets
    goal = rand(n, 1, 1) * 0.8 - 0.4
    act = rand(n, 1, 32, 8) * 2 - 1
    if shift:
        act = act.sign() * act.abs().sqrt()
    a = arm.repeat(reps, 1, 1, 1)
    o = x.repeat(reps, 1, 1, 1)
    for t in range(8):
        u = act[..., t]
        o = (
            (0.94 if shift else 0.98) * o
            + (0.2 if shift else 0.16) * ((a - o).abs() < (0.21 if shift else 0.25)) * u
            + 0.025 * torch.randn(reps, n, 2, 32, device="cuda")
        )
        a = a + 0.12 * u
    y = -(o - goal).square()
    # Use commanded trajectories, initial state and goal, no outcome feature.
    path = arm[..., None] + act.cumsum(-1) * 0.12
    phi = torch.cat(
        [
            act,
            path - arm[..., None],
            (path - arm[..., None]).square(),
            act.mean(-1, keepdim=True).square(),
        ],
        -1,
    )
    phi -= phi.mean(2, keepdim=True)
    c = (goal - arm).clamp(-1, 1)
    f = torch.cat([c, c.square(), arm], 2)
    h = offsets.expand(n, -1, 32) / 0.18
    return phi[:, 0], f[:, 0], h, y.mean(0)


def design(P, c, h, mode):
    a = torch.cat([torch.ones_like(c[:, :1]), c], 1)
    b = a
    if mode == "global":
        b = a[:, :1]
    if mode == "erased":
        h = h * 0
    if mode == "shuffle":
        b = a.roll(1, 0)
    x = a[:, None, None, :].expand(-1, 2, 32, -1)
    t = h[..., None] * b[:, None, None]
    return (torch.cat([x, t], 3)[..., None] * P[:, None, :, None, :]).flatten(3)


def run(g):
    setup(f"contact{g}")
    torch.set_default_dtype(torch.float64)
    rows = []
    for seed in range(g, 20, 2):
        torch.manual_seed(3541 + seed)
        a, c, h, y = bank(512, False, 4)
        panels = [bank(256, False, 32), bank(256, True, 32)]
        for mode in ["global", "conditional", "erased", "shuffle"]:
            M = design(a, c, h, mode).flatten(0, 2)
            t = (y - y.mean(2, keepdim=True)).flatten()
            W = torch.linalg.solve(
                M.T @ M + 0.1 * torch.eye(M.size(1), device="cuda"), M.T @ t
            )
            for i, (p, b, k, u) in enumerate(panels):
                r = design(p, b, k, mode) @ W
                best = u.max(2, keepdim=True).values
                delta = best - u.gather(2, r.argmax(2, keepdim=True))
                gap = best.mean(1)[:, 0] - u.mean(1).amax(1)
                diff = lambda z: (z[:, 0] - z[:, 1]) - (z[:, 0] - z[:, 1]).mean(
                    1, keepdim=True
                )
                mse = (diff(r) - diff(u)).square().mean()
                rows.append(
                    [
                        seed,
                        mode,
                        i,
                        float(delta.mean()),
                        float((delta < 0.01).all(1).double().mean()),
                        float(gap.mean()),
                        float(mse),
                    ]
                )
    with (O / f"contact{g}.csv").open("w") as f:
        f.write("seed,method,shift,regret,both_eps,blind_regret,effect_mse\n")
        csv.writer(f, lineterminator="\n").writerows(rows)
    print(len(rows))


if __name__ == "__main__":
    run(int(os.environ["CUDA_VISIBLE_DEVICES"]))
