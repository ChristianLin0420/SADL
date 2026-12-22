"""Controlled phase transition and separate branched contact control."""

import sys, csv, itertools
from .common import *


def table(name, rows):
    with (O / f"{name}.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(g):
    setup(f"synthetic{g}")
    torch.set_default_dtype(torch.double)
    grid = list(
        itertools.product(
            [0.0, 0.5, 0.9, 1.1], [0.0, 0.25, 0.5, 1.0], [0.0, 0.5, 0.9, 1.0, 1.1, 2.0]
        )
    )
    x = torch.tensor(grid, device="cuda")
    rows = []
    contact = []
    for s in range(g, 20, 2):
        torch.manual_seed(26000 + s)
        q, v = torch.linalg.qr(torch.randn(24, 24, device="cuda"))[0][:, :2].T
        B = torch.linalg.qr(torch.randn(24, 24, device="cuda"))[0]
        r, t = B[:, :2].T
        beta = 0.35
        alpha, frac, factor = x.T
        m = alpha * beta
        read = (1 - frac.square()).sqrt()[:, None] * r + frac[:, None] * t
        projection = read - (read @ r)[:, None] * r
        norm = projection.norm(dim=1)
        R = (m + 0.02) * factor / torch.where(frac > 0, frac, 1.0)
        # Learned rank-one direction from the oriented feature difference, with protected arm r.
        for name, feature, sign in [
            ("available", q, 1),
            ("z_only", q * 0, 1),
            ("erased", q * 0, 1),
            ("wrong_pair", q, -1),
        ]:
            pair = torch.stack([v + feature, v - feature])
            diff = (pair[0] - pair[1]) / 2
            W = (
                sign
                * R[:, None, None]
                * torch.einsum(
                    "bi,j->bij",
                    projection / norm.clamp_min(1.0e-12)[:, None],
                    diff / diff.norm().clamp_min(1.0e-12),
                )
            )
            W[frac == 0] = 0
            z = torch.einsum("bij,pj->bpi", W, pair)
            drift = abs(z @ r).max().item()
            gap = m[:, None] + (z * read[:, None]).sum(2)
            margin = torch.minimum(gap[:, 0], -gap[:, 1])
            analytic = sign * R * frac * (name in ["available", "wrong_pair"]) - m
            err = abs(margin - analytic)
            assert err.max() < 1.0e-10 and drift < 1.0e-10
            for j, (a, p, k) in enumerate(grid):
                rows.append(
                    dict(
                        seed=s,
                        mode=name,
                        arm_ratio=a,
                        free=p,
                        budget_ratio=k,
                        margin=margin[j].item(),
                        theory=analytic[j].item(),
                        error=err[j].item(),
                        drift=drift,
                        robust=int(a < 1 and margin[j] > 0.02 + 1.0e-10),
                    )
                )
        # Exact one-dimensional decisions on a second, nonlinear contact family.
        n = 512
        arm = torch.rand(n, 1, 1, device="cuda") * 0.8 - 0.4
        obj = arm + torch.tensor([-0.18, 0.18], device="cuda")[None, :, None]
        goal = torch.rand(n, 1, 1, device="cuda") * 0.6 - 0.3
        actions = torch.rand(n, 1, 32, 8, device="cuda") * 2 - 1
        for setting, rho, k, d in [
            ("base", 0.98, 0.16, 0.25),
            ("held", 0.93, 0.28, 0.19),
        ]:
            o = obj
            xx = arm
            for step in range(8):
                u = actions[..., step]
                o = rho * o + k * ((xx - o).abs() < d) * u
                xx = xx + 0.12 * u
            value = -(o - goal).square()
            oracle = value.amax(2).mean(1)
            blind = value.mean(1).amax(1)
            assert (oracle >= blind - 1.0e-12).all()
            epsilon = 0.001
            acceptable = value >= value.amax(2, keepdim=True) - epsilon
            score = value + torch.randn_like(value) * 0.005
            inside = score.masked_fill(~acceptable, -torch.inf).amax(2)
            outside = score.masked_fill(acceptable, -torch.inf).amax(2)
            cert = (inside - outside) > 0.002
            possible = score >= score.amax(2, keepdim=True) - 0.002
            assert torch.equal(cert, ~(possible & ~acceptable).any(2))
            contact.append(
                dict(
                    seed=s,
                    setting=setting,
                    n=n,
                    blind_gap=(oracle - blind).mean().item(),
                    conflict=(oracle > blind + 1.0e-10).double().mean().item(),
                    certified=cert.double().mean().item(),
                )
            )
    table(f"phase{g}", rows)
    table(f"contact{g}", contact)
    print(len(rows), len(contact))


if __name__ == "__main__":
    main(int(sys.argv[1]))
