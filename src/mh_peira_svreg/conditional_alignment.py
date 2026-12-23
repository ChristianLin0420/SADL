"""Cross-episode moment products for one observed action block."""

import torch


def whiten(z):
    rows = z.flatten(0, 1)
    x = rows - rows.mean(0)
    cov = x.T @ x / len(x)
    floor = (0.01 * cov.diag().mean()).clamp_min(1e-6)
    L = torch.linalg.cholesky(
        cov + floor * torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    )
    return torch.linalg.solve_triangular(L, x.T, upper=False).T.reshape_as(z)


def scores(z, f, q, episode, direct=False):
    # Inputs are B x frames x dim. Each q row describes a transition.
    if (
        z.ndim != 3
        or z.size(1) < 2
        or f.shape[:2] != z.shape[:2]
        or q.shape[:2] != z[:, :-1].shape[:2]
    ):
        raise ValueError("need aligned current and successor pairs")
    if episode.shape != (len(z),):
        raise ValueError("need actual episode IDs")
    groups = [torch.where(episode % 2 == i)[0] for i in range(2)]
    if any(len(g) == 0 for g in groups):
        raise ValueError("need both episode folds")

    def split(x):
        return [x.index_select(0, g).flatten(0, 1) for g in groups]

    a, b = split(q)

    def moment(x, y):
        x0, x1 = split(x[:, :-1])
        y0, y1 = split(y[:, 1:])
        if direct:

            def mean(u, v, p):
                return torch.einsum("ij,ik,il->jkl", u, v, p) / len(u)

            return (mean(x0, y0, a) * mean(x1, y1, b)).sum()
        return ((a @ b.T) * (x0 @ x1.T) * (y0 @ y1.T)).mean()

    f = f.detach()
    forward = moment(z, f)
    return dict(J=moment(z, z), S=0.5 * (forward + moment(f, z)), forward=forward)
