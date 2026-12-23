"""Frozen visual reference audit. Fit axes on probe episodes, estimate on training only."""

from .aux import *
from torch.nn.functional import normalize
import csv


@torch.no_grad()
def run():
    receive("rotation")
    d = Data()
    aux = Auxiliary(d)
    rng = np.random.default_rng(9542)
    ix = d.offset[d.probe] + rng.integers(d.l[d.probe] - 39)
    X = torch.cat(
        [
            shrink(pix(torch.tensor(d.read(q), device="cuda")))
            for q in np.array_split(ix, 8)
        ]
    )
    f = ((X - aux.mu) @ aux.w).double()
    s = d.x[ix]
    s = torch.tensor(
        np.c_[s[:, :4], np.sin(s[:, 4]), np.cos(s[:, 4])],
        device="cuda",
        dtype=torch.double,
    )
    s = (s - s.mean(0)) / s.std(0)
    axes = torch.linalg.solve(
        f.T @ f + len(f) * 0.1 * torch.eye(512, device="cuda"), f.T @ s
    )
    axes = torch.linalg.qr(axes).Q
    # Separate train episodes for deriving coefficients and testing signed derivatives.
    halves = []
    for ids in [d.train[:8192], d.train[8192:16384]]:
        idx = d.offset[ids] + rng.integers(d.l[ids] - 39)
        rows = []
        for ix in np.split(idx, 64):
            x, a, ix = get(batch(d, ix))
            f, q, ep = aux.inputs(x, a, ix)
            rows.append((f.double() @ axes * np.sqrt(512), q.double()))
        f = torch.cat([r[0] for r in rows])
        q = torch.cat([r[1] for r in rows])
        halves.append(
            (f[:, :-1].flatten(0, 1), f[:, 1:].flatten(0, 1), q.flatten(0, 1))
        )
    pairs = [(i, j) for i in range(2) for j in range(2, 6)]
    panels = []
    for h, (x, y, q) in enumerate(halves):
        for control, r in [("actual", q), ("shuffled", q.roll(231, 0))]:
            for i, j in pairs:
                xx = x[:, [i, j]]
                yy = y[:, [i, j]]
                mat = torch.einsum("ni,nj,nk->kij", xx, yy, r) / len(xx)
                for beta in [0, 0.25, 0.5, 0.75, 1]:

                    def score(t):
                        p = torch.tensor(
                            [np.cos(t), np.sin(t)], device="cuda", dtype=torch.double
                        )
                        comp = ((p @ mat @ p) ** 2).sum()
                        exposed = 0.5 * (
                            (p @ mat).square().sum() + (mat @ p).square().sum()
                        )
                        return float((1 - beta) * comp + beta * exposed)

                    dlt = float((mat[:, 1, 1] ** 2 - mat[:, 0, 0] ** 2).sum())
                    D = float((mat[:, 1, 1] - mat[:, 0, 0]).square().sum())
                    for p in (0.0, 0.01, 0.2, 0.5, 0.8, 0.99):
                        t = np.arcsin(np.sqrt(p))
                        eps = 1e-4
                        l, u, v = score(t - eps), score(t), score(t + eps)
                        panels.append(
                            [
                                h,
                                control,
                                i,
                                j,
                                beta,
                                p,
                                dlt,
                                D,
                                2
                                * np.sqrt(p * (1 - p))
                                * (dlt - (1 - beta) * D * (1 - 2 * p)),
                                (v - l) / (2 * eps),
                                (v + l - 2 * u) / eps**2,
                            ]
                        )
    with open(T / "rotation.csv", "w") as fp:
        wr = csv.writer(fp)
        wr.writerow(
            "half control arm object beta start delta D diagonal grad curvature".split()
        )
        wr.writerows(panels)
    print(len(panels), "complete")


if __name__ == "__main__":
    run()
