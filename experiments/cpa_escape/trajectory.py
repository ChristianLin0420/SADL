"""Acquisition with an adaptive rank-two linear predictive subspace. No mask intervention."""

from .collect import *
from .direction import solve, atom
import csv


def design(seed, pressure):
    torch.manual_seed(40483 + seed)

    def rand(*s):
        return torch.randn(*s, device="cuda", dtype=torch.float64)

    rho = torch.tensor([0.96, 0.9, 0.8], device="cuda", dtype=torch.float64)

    def stream(scale):
        x = rand(256, 3) * rho.new_tensor(scale)
        return x, rho * x + rand(256, 3) * (1 - rho.square()).sqrt() * rho.new_tensor(
            scale
        )

    # reduced-rank predictor uses the right singular space of whitened cross moment
    X = rand(1024, 3)
    val = rand(2048, 3)
    xx = torch.zeros(3, 3, device="cuda", dtype=torch.float64)
    xy = xx.clone()

    def score(z):
        u = z[:1024]
        v = z[1024:]
        W = torch.linalg.solve(u.T @ u + torch.eye(2, device="cuda") * 0.001, u.T @ X)
        return (1 - (v @ W - val).square().mean(0) / val.square().mean(0)), W

    allx = torch.cat([X, val])
    for t in range(161):
        if t > 0:
            scale = (
                [1.5, 1.1, 0.45]
                if t <= 48 or t > 128 or not pressure
                else [1.9, 0.45, 1.1]
            )
            x, y = stream(scale)
            xx = 0.90 * xx + 0.1 * (x.T @ x / 256)
            xy = 0.90 * xy + 0.1 * (x.T @ y / 256)
        if t % 8:
            continue
        if t:
            s, V = torch.linalg.eigh(xx)
            root = (V * s.rsqrt()) @ V.T
            U = root @ torch.linalg.svd(root @ xy).U[:, :2]
        else:
            U = rand(3, 2)
        U = torch.linalg.qr(U)[0]
        Z = allx @ U
        r, w = score(Z)
        yield dict(
            seed=seed,
            pressure=int(pressure),
            step=t,
            method="ordinary",
            arm=float(r[0]),
            object=float(r[1]),
            other=float(r[2]),
            error=0,
        )
        if t != 128:
            continue
        # The old decoder for arm is protected. Refit all diagnostic probes on train only.
        h = torch.stack([-w[1, 0], w[0, 0]])
        h = h / h.norm()
        # One unused coordinate can be repurposed. Start by retaining its incumbent value.
        # Candidate decisions depend on the protected estimate plus that coordinate.
        # Interventions use one fresh visual coordinate and the present latent as features.
        A = [rand(512, 1) for _ in range(3)]
        u = torch.linspace(-1, 1, 9, device="cuda")

        def fields(pair):
            a, o, n = A
            obs = torch.stack(
                [
                    a.expand(-1, 2),
                    o + o.new_tensor([-0.85, 0.85]) if pair else rand(512, 2),
                    n.expand(-1, 2),
                ],
                -1,
            )
            z = obs @ U
            old = z @ h
            phi = torch.cat([obs, old[..., None]], -1)
            phi = phi / phi.norm(dim=-1, keepdim=True).clamp_min(1)
            y = (-2 * (0.4 * obs[..., 0, None] + obs[..., 1, None] + u).square()).exp()
            b = -(0.4 * (z @ w[:, 0])[..., None] + old[..., None] + u).square() * 0.5
            p = b.softmax(-1)
            grad = (-(p * (y - (p * y).sum(-1, keepdim=True))) * u).sum(-1)
            return phi, grad

        a, g = fields(False)
        c, j = fields(True)
        mean = lambda x: x.mean((0, 1))
        M = (
            torch.stack(
                [
                    mean(a * g[..., None]),
                    mean(c * j[..., None]),
                    mean((c - c.flip(1)) * j[..., None]) / 2,
                ]
            )
            .cpu()
            .numpy()[:, None, :]
        )
        H, _ = solve(M)
        for key, update in [("cpa", H), ("ordinary_pg", atom(M[0] + M[1])[0])]:
            phi = torch.cat([allx, (Z @ h)[:, None]], -1)
            phi = phi / phi.norm(dim=-1, keepdim=True).clamp_min(1)
            z = Z + (phi @ torch.tensor(update, device="cuda").T) * h[None]
            rr, _ = score(z)
            yield dict(
                seed=seed,
                pressure=int(pressure),
                step=t,
                method=key,
                arm=float(rr[0]),
                object=float(rr[1]),
                other=float(rr[2]),
                error=float(((z - Z) @ w[:, 0]).abs().max()),
            )


def run(j):
    mark("trajectory" + str(j))
    rows = []
    for s in range(j, 20, 2):
        for p in [False, True]:
            rows.extend(design(s, p))
    with open(T / f"traj{j}.csv", "w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows))


if __name__ == "__main__":
    run(int(sys.argv[1]))
