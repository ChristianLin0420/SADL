"""Closed dual over a single reversal, projected primal, frozen content probes."""

from .head import *
import csv


def projection(c):
    q = torch.linalg.qr(c.double().T, mode="reduced")[0]
    return torch.eye(192, device="cuda", dtype=q.dtype) - q @ q.T


def bounds(a, b, c, d, R):
    # two normals a,b with offsets c,d. Compact norm-ball dual.
    diff = a - b
    lo, hi = torch.zeros_like(c), torch.ones_like(c)
    for _ in range(55):
        t = (lo + hi) / 2
        v = b + t[:, None] * diff
        deriv = c - d + R * (v * diff).sum(1) / v.norm(dim=1).clamp_min(1.0e-15)
        lo, hi = torch.where(deriv < 0, t, lo), torch.where(deriv >= 0, t, hi)
    t = (lo + hi) / 2
    v = b + t[:, None] * diff
    upper = d + t * (c - d) + R * v.norm(dim=1)
    w = v / v.norm(dim=1, keepdim=True).clamp_min(1.0e-15) * R
    lower = torch.minimum(c + (a * w).sum(1), d + (b * w).sum(1))
    assert (lower <= upper + 1.0e-9).all()
    return lower, upper


def prep(s, tag, k="B"):
    if tag == "old":
        d = [np.load(R / f"{q}.npz") for q in ("rotation", "translation")]
        acts = np.concatenate([j["actions"] for j in d])
        truth = np.concatenate(
            [
                np.load(J / f"{q}_truth.npz")["y"][..., 8]
                for q in ("rotation", "translation")
            ]
        )
        x = old(s, k)[:, 256:]
    else:
        d = np.load(D / f"{tag}.npz")
        acts = d["actions"]
        truth = d["y"][..., 8]
        x = T(np.load(D / f"{s}_{tag}_{k}.npy"))
    return acts, truth, x


def audit(s, tag):
    w, h = restore(s, "B")
    a, y, x = prep(s, tag)
    m = phi(design(a, x[0, :, 2], np.zeros((len(a), 10, 2))), w, h)[:, :, 0].double()
    z = ((x[0, :, :2] - w["center"]) / w["scale"]).double()
    f = ((x[1, :, :2] - w["hmu"]) / w["hsd"]).double()
    normratio = z.square().mean().sqrt() / f.square().mean().sqrt()
    ix, u, v = np.where(
        (y[:, 0, :, None] - y[:, 1, :, None] == 1)
        & (y[:, 1, None, :] - y[:, 0, None, :] == 1)
    )
    vec = m[ix, u] - m[ix, v]
    delta = vec[:, 1:]
    q = vec[:, :1] + (z[ix] * delta[:, None]).sum(2)
    rows = []
    for protected in [True, False]:
        vv = delta @ projection(w["C"]) if protected else delta
        # For one command pair all useful updates align with the projected readout.
        for source, X in [("h", f), ("z", z)]:
            a1, a2 = (X[ix] * vv.norm(dim=1)[:, None, None]).unbind(1)
            for budget in [0.025, 0.1, 0.25, 1.0]:
                low, high = bounds(a1, -a2, q[:, 0], -q[:, 1], budget)
                assert (high - low).max() < 1.0e-6
                for j, (l, r) in enumerate(zip(low.tolist(), high.tolist())):
                    rows.append(
                        dict(
                            seed=s,
                            tag=tag,
                            block=int(ix[j]),
                            a=int(u[j]),
                            b=int(v[j]),
                            protected=int(protected),
                            source=source,
                            budget=budget,
                            before=min(float(q[j, 0]), -float(q[j, 1])),
                            lower=l,
                            upper=r,
                        )
                    )
    with open(O / f"{s}_{tag}_cert.csv", "w") as file:
        wri = csv.DictWriter(file, list(rows[0]))
        wri.writeheader()
        wri.writerows(rows)
    print(s, tag, len(ix), normratio.item(), max(i["upper"] - i["lower"] for i in rows))


def content(s):
    targets = np.concatenate(
        [
            np.load(R / f"{p}.npz")["source"]
            for p in ("train", "rotation", "translation")
        ]
    ).reshape(-1, 5)
    y = T(np.c_[targets[:, :4], np.sin(targets[:, 4]), np.cos(targets[:, 4])]).double()
    y = (y - y[:512].mean(0)) / y[:512].std(0)
    ans = {}
    for k in ["A", "B", "H", "S"]:
        for ix, name in enumerate(["z", "h"]):
            x = old(s, k)[ix, :, :2].flatten(0, 1).double()
            x = (x - x[:512].mean(0)) / x[:512].std(0).clamp_min(1.0e-5)
            w = torch.linalg.solve(
                x[:512].T @ x[:512] + 5 * torch.eye(192, device="cuda"),
                x[:512].T @ y[:512],
            )
            ans[k + name] = (
                (x[512:] @ w - y[512:]).square().reshape(-1, 3, 2).mean((0, 2)).tolist()
            )
    (O / f"{s}_probe.json").write_text(json.dumps(ans))
    print(ans)


if __name__ == "__main__":
    s = int(sys.argv[1])
    setup(f"{s}_cert_{sys.argv[2]}")
    if sys.argv[2] == "old":
        content(s)
    audit(s, sys.argv[2])
