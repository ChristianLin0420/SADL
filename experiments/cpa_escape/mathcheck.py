"""Independent float64 autograd checks of the local objective and the solver."""

from .collect import *
from .direction import solve, atom, payoff


def run(j):
    mark("math" + str(j))
    torch.manual_seed(745 + j)
    torch.set_default_dtype(torch.float64)
    rows = []
    for i in range(24):
        n, k, p, q = 32, 5 + 2 * j, 8, 10
        unit = lambda x: x / x.norm(dim=-1, keepdim=True).clamp_min(1.0)
        rand = lambda *s: torch.randn(*s, device="cuda")
        y = (rand(n, k) > 0).double()
        y[0] = 1
        y[1] = 0
        b = rand(n, k)
        phi = unit(rand(n, q))
        d = unit(rand(n, k, p))
        h = rand(p, q)
        h = (h / torch.linalg.matrix_norm(h, ord="nuc")).requires_grad_()

        def value(u, b=b, d=d, y=y):
            return (
                (((phi @ u.T)[:, None, :] * d).sum(2).add(b).softmax(1) * y)
                .sum(1)
                .mean()
            )

        z = h.detach() * 0
        z.requires_grad_()
        grad = torch.autograd.grad(value(z), z)[0]
        pi = b.softmax(1)
        weights = pi * (y - (y * pi).sum(1, keepdim=True))
        M = (weights[:, :, None] * d).sum(1).T @ phi / n
        err = (grad - M).abs().max()
        ix = torch.randperm(k, device="cuda")
        perm = (value(h) - value(h, b[:, ix], d[:, ix], y[:, ix])).abs()
        t = 1e-5
        fd = ((value(h * t) - value(-h * t)) / (2 * t) - (h * M).sum()).abs()
        gap = min(
            float(
                (
                    value(step * h) - value(z) - step * (M * h).sum() + step**2 / 2
                ).detach()
            )
            for step in [0.001, 0.01, 0.1, 0.5, 1.0]
        )
        assert (
            gap >= -1e-10
            and float(err) < 1e-12
            and float(perm.detach()) < 1e-12
            and float(fd.detach()) < 1e-8
        )
        assert (weights[2:][y[2:] > 0] >= -1e-12).all() and weights[
            :2
        ].abs().max() < 1e-12
        rows.append([float(err), float(perm.detach()), float(fd.detach()), gap])
    # A zero-factor stationary point with negative curvature for the loss.
    M = M.cpu().numpy()
    U, s, V = np.linalg.svd(M, full_matrices=False)
    x = torch.tensor(U[:, 0], device="cuda")
    v = torch.tensor(V[0], device="cuda")
    loss = lambda a: -value(a**2 * x[:, None] * v[None, :])
    a = torch.zeros((), device="cuda", requires_grad=True)
    second = torch.autograd.functional.hessian(loss, a)
    assert abs(float(second) + 2 * s[0]) < 1e-10
    tied = np.stack([np.diag(r) for r in np.eye(3)])
    _, rank = solve(tied)
    assert rank["rank"] == 3
    _, opp = solve(np.stack([M, -M]))
    assert opp["upper"] < 1e-8
    result = dict(
        batch=j,
        auto=max(r[0] for r in rows),
        permutation=max(r[1] for r in rows),
        fd=max(r[2] for r in rows),
        slack=min(r[3] for r in rows),
        hessian=float(second),
        theory=-2 * s[0],
        rank=rank["rank"],
        opposing=opp["upper"],
    )
    (T / f"proof{j}.json").write_text(json.dumps(result, default=float))
    print(result)


if __name__ == "__main__":
    run(int(sys.argv[1]))
