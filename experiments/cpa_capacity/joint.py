"""Diagnostic only. Never use the held-out witness as training data."""

from .solve import *


def upper(a, b, c, d, R):
    # dual t for the optimal single-pair constraint
    lo, hi = torch.zeros_like(c), torch.ones_like(c)
    for _ in range(60):
        t = (lo + hi) / 2
        v = b + t[:, None] * (a - b)
        df = c - d + R * (v * (a - b)).sum(1) / v.norm(dim=1).clamp_min(1.0e-15)
        lo, hi = torch.where(df < 0, t, lo), torch.where(df >= 0, t, hi)
    return (lo + hi) / 2


def pack(conflict):
    # Any matching provides a rigorous bound. No maximum matching is needed.
    edges = np.transpose(np.nonzero(np.triu(conflict, 1)))
    degree = conflict.sum(0)
    rank = degree[edges[:, 0]] + degree[edges[:, 1]]
    picked = []
    used = set()
    for i, j in edges[rank.argsort(kind="stable")]:
        if i not in used and j not in used:
            picked.append((int(i), int(j)))
            used.update((i, j))
    return picked


def run(s):
    setup(f"{s}_joint")
    w, h = restore(s, "B")
    act, y, x = prep(s, "conflict")
    pred = phi(design(act, x[0, :, 2], np.zeros((len(act), 10, 2))), w, h)[
        :, :, 0
    ].double()
    z = ((x[0, :, :2] - w["center"]) / w["scale"]).double()
    f = ((x[1, :, :2] - w["hmu"]) / w["hsd"]).double()
    ix, u, v = np.where(
        (y[:, 0, :, None] - y[:, 1, :, None] == 1)
        & (y[:, 1, None, :] - y[:, 0, None, :] == 1)
    )
    vec = pred[ix, u] - pred[ix, v]
    q = vec[:, :1] + (z[ix] * vec[:, None, 1:]).sum(2)
    acts = vec[:, 1:] @ projection(w["C"])
    norm = acts.norm(dim=1)
    result = {}
    data = dict(ix=ix, a=u, b=v, prior=torch.minimum(q[:, 0], -q[:, 1]).cpu().numpy())
    updates = torch.load(D / f"{s}_updates.pt", weights_only=True)
    for k, g, mode in [("h", f, "CPA"), ("z", z, "zonly")]:
        a, b = (g[ix] * norm[:, None, None]).unbind(1)
        lo, hi = bounds(a, -b, q[:, 0], -q[:, 1], 0.25)
        assert (hi - lo).max() < 1.0e-6
        t = upper(a, -b, q[:, 0], -q[:, 1], 0.25)
        row = t[:, None] * g[ix, 0] - (1 - t[:, None]) * g[ix, 1]
        bias = t * q[:, 0] - (1 - t) * q[:, 1]
        feasible = lo > 0.02 + 1.0e-8
        ind = torch.where(feasible)[0]
        # Frobenius Gram of the weighted outer products.
        gram = (row[ind] @ row[ind].T) * (acts[ind] @ acts[ind].T)
        diag = gram.diagonal()
        two = (
            bias[ind, None]
            + bias[ind][None, :]
            + 0.25 * (diag[:, None] + diag[None, :] + 2 * gram).clamp_min(0).sqrt()
        ) / 2
        impossible = (two < 0.02 - 1.0e-7).cpu().numpy()
        assert not np.diag(impossible).any()
        edges = pack(impossible)
        pair = ind[torch.tensor(edges, dtype=torch.long, device="cuda").reshape(-1, 2)]
        post = q + ((g[ix] @ updates[mode].double()) * vec[:, None, 1:]).sum(2)
        margin = torch.minimum(post[:, 0], -post[:, 1])
        assert (margin <= hi + 1.0e-5).all()
        result[k] = dict(
            total=len(ix),
            individual=len(ind),
            excluded=len(edges),
            joint_upper=len(ind) - len(edges),
            post=int((margin > 0.02).sum()),
            max_gap=float((hi - lo).max()),
            rms=float((g @ updates[mode].double()).square().mean().sqrt()),
        )
        data.update(
            {
                k + "_lo": lo.cpu().numpy(),
                k + "_hi": hi.cpu().numpy(),
                k + "_post": margin.cpu().numpy(),
                k + "_edges": pair.cpu().numpy(),
                k + "_t": t.cpu().numpy(),
                k
                + "_upper2": two[
                    torch.tensor(edges, device="cuda", dtype=torch.long).reshape(-1, 2)[
                        :, 0
                    ],
                    torch.tensor(edges, device="cuda", dtype=torch.long).reshape(-1, 2)[
                        :, 1
                    ],
                ]
                .cpu()
                .numpy(),
            }
        )
    print(result)
    (O / f"{s}_joint.json").write_text(json.dumps(result))
    np.savez_compressed(O / f"{s}_witness.npz", **data)


if __name__ == "__main__":
    run(int(sys.argv[1]))
