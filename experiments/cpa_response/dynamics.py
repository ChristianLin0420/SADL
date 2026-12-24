"""Checkpoint-resolved factorial energies and differential sensitivity."""

from .features import *
import pandas as pd


def center(a, n):
    return a - a.mean(n, keepdim=True)


def energy(x):
    return x.square().mean().item()


def compare(a, b):
    x, y = [center(v.flatten(0, -2), 0).double() for v in [a, b]]
    return float(
        (x.T @ y).square().sum()
        / ((x.T @ x).norm() * (y.T @ y).norm()).clamp_min(1e-15)
    )


def spectrum(x):
    s = torch.linalg.svdvals(x.reshape(-1, x.shape[-1]).double())
    p = s.square() / s.square().sum().clamp_min(1e-24)
    return (
        dict(
            stable=float(1 / p[0].clamp_min(1e-20)),
            rank=float(torch.exp(-torch.special.xlogy(p, p).sum())),
            top=float(p[0]),
        ),
        s.cpu().numpy(),
    )


def components(y):
    # Average over each 2 x 8 balanced group. Orthogonality is within group.
    grand = y.mean((1, 2), keepdim=True)
    pose = y.mean(2, keepdim=True) - grand
    act = y.mean(1, keepdim=True) - grand
    gamma = center(center(y, 1), 2)
    np.testing.assert_allclose(
        energy(y - grand),
        energy(pose) + energy(act) + energy(gamma),
        rtol=2e-4,
        atol=1e-8,
    )
    return pose, act, gamma


def jacobian(m, z, u):
    # Exact batched VJP for the first ten action coordinates. One row per output coordinate.
    def grad(x):
        a = u[:, 0, 0].repeat_interleave(192, 0).detach().requires_grad_(True)
        b = x.repeat_interleave(192, 0)
        out = m.predict(b[:, None], m.action_encoder(a[:, None]))[:, 0]
        J = torch.autograd.grad(
            out, a, torch.eye(192, device="cuda").repeat(len(x), 1)
        )[0].view(len(x), 192, 10)
        return J

    left, right = z.chunk(2, dim=1)
    mid = z.mean(1)
    diff = right[:, 0] - left[:, 0]
    direction = diff / diff.norm(dim=1, keepdim=True).clamp_min(1e-8)
    j0 = grad(mid)
    d = (grad(mid + 0.01 * direction) - grad(mid - 0.01 * direction)) / 0.02
    j1 = grad(z[:, 0])
    j2 = grad(z[:, 1])
    sec = (j2 - j1) / diff.norm(dim=1)[:, None, None].clamp_min(1e-8)
    return [v.detach() for v in [j0, d, sec]]


def run(j):
    receive(f"response_dynamics{j}")
    s = 9501 + j
    m = model(911).eval()
    setup(m, s)
    for p in m.parameters():
        p.requires_grad_(False)
    data = [read(f"p{i}.npz") for i in range(24)]

    def stack(k):
        return np.stack([a[k] for a in data])

    sc = read("n0.npz")
    u = gpu(((stack("cmd")[:, :8] - sc["mean"]) / sc["std"]).reshape(24, 8, 5, 10))
    init = stack("init").reshape(-1, 224, 224, 3)
    end = stack("images").reshape(24, 2, 16, 3, 224, 224, 3)[:, :, :8]
    x = np.concatenate([init, end[:, :, :, 0].reshape(-1, 224, 224, 3)])
    rows = []
    spec = {}
    ref = {}
    jac = []
    for k in [100, 0, 2, 5, 10, 20, 40, 60, 80]:
        m.load_state_dict(
            torch.load(
                T / f"models/{s}_host_normal/m{k}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        allv = [
            layers(m, pix(torch.as_tensor(a, device="cuda")))
            for a in np.array_split(x, 6)
        ]
        v = {key: torch.cat([a[key] for a in allv]) for key in allv[0]}
        z = v["code"][:48].view(24, 2, 192)
        pred = rollout(m, z.flatten(0, 1), u.repeat_interleave(2, 0)).reshape(
            24, 2, 8, 6, 192
        )
        for h, t in enumerate([1, 3, 5]):
            v[f"free{t}"] = torch.cat(
                [z.flatten(0, 1), pred[:, :, :, t].reshape(-1, 192)]
            )
            if t > 1:
                e = end[:, :, :, h].reshape(-1, 224, 224, 3)
                v[f"actual{t}"] = torch.cat(
                    [z.flatten(0, 1)] + [encode(m, a) for a in np.array_split(e, 6)]
                )
        for key, q in v.items():
            y = q[48:].view(24, 2, 8, -1)
            po, ac, ga = components(y)
            if k == 100:
                ref[key] = q
            info, svals = spectrum(ga)
            spec[f"{key}_{k}"] = svals
            row = dict(
                seed=s,
                step=k,
                layer=key,
                pose=energy(po),
                action=energy(ac),
                interaction=energy(ga),
                cka=compare(q, ref[key]),
                **info,
            )
            if key.startswith("free"):
                target = v[
                    {"free1": "code", "free3": "actual3", "free5": "actual5"}[key]
                ][48:].view_as(y)
                for name, w, e in zip(
                    ["pose", "action", "cross"], [po, ac, ga], components(target)
                ):
                    row[name + "_r2"] = 1 - energy(w - e) / max(energy(e), 1e-14)
                row["common_error"] = energy((y - target).mean((1, 2)))
            rows.append(row)
        J = jacobian(m, z[:8], u[:8])
        for label, tensor in zip(["action", "mixed", "secant"], J):
            spec[f"jac_{label}_{k}"] = torch.linalg.svdvals(tensor).cpu().numpy()
            jac.append(
                dict(
                    seed=s,
                    step=k,
                    kind=label,
                    rms=energy(tensor) ** 0.5,
                    **spectrum(tensor)[0],
                    alignment=compare(J[1], J[2]),
                )
            )
        print(s, k)
    np.savez(D / f"singular{j}.npz", **spec)
    pd.DataFrame(rows).to_csv(D / f"dyn{j}.csv", index=False)
    pd.DataFrame(jac).to_csv(D / f"jac{j}.csv", index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]))
