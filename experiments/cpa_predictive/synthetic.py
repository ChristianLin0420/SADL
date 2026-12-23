"""Controlled finite feature study. Common matched H1 training, then a single final exchange."""

from .cache import *
from .solver import solve
from .verify import save
from experiments.linear_dynamics.env import generate, observation_mixing
from mh_peira_svreg.mh_peira import direct_mh_peira_energy
from itertools import product


def osc(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(64, 8))
    S = []
    c = np.cos(0.28)
    s = np.sin(0.28)
    M = np.array([[c, s], [-s, c]])
    for i in range(384):
        if i >= 320:
            S.append(x.copy())
        a = rng.normal(size=(64, 2))
        u = x[:, :2]
        o = x[:, 2:4]
        v = x[:, 4:]
        h = np.exp(-((u - o) ** 2).sum(1, keepdims=True) / 0.45)
        x = np.c_[
            0.9 * u @ M + 0.35 * a,
            0.975 * o @ M.T + 0.35 * h * a + 0.035 * rng.normal(size=o.shape),
            0.2 * v + rng.normal(size=v.shape),
        ]
    return np.stack(S, axis=1), 0.975 * M.T


def sample(seed, world):
    r = 0.35 if world == "rare" else 0.9
    if world == "osc":
        x, M = osc(seed)
        r = np.sqrt(0.45)
    else:
        x, M = generate(seed, 64, 65, radius=r)["states"][:, :64], np.eye(2) * 0.995
    x = x.reshape(-1, 8).astype("d")
    h = ((x[:, :2] - x[:, 2:4]) ** 2).sum(1, keepdims=True)
    return (
        x,
        r,
        (np.exp(-h / (r * r)) if world == "osc" else (h < r * r).astype("d")),
        M,
    )


def cpu(t):
    return t.detach().cpu().numpy()


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def exchange(X, w, state, y, seed):
    # Features whitened on independent geometry episodes. Keep all but slot 2.
    n = 768
    U = np.delete(w, 2, axis=1)
    X = X - X[:n].mean(0)
    Z = X[:n] @ U
    R = np.eye(X.shape[1]) - U @ np.linalg.pinv(Z) @ X[:n]
    old = R @ w[:, 2]
    sd = np.sqrt(((X[:n] @ old) ** 2).mean())
    old /= sd
    V = R - np.outer(old, (X[:n] @ old) @ X[:n] @ R / n)
    _, ss, L = np.linalg.svd(X[:n] @ V, full_matrices=False)
    ok = ss > ss.max() * 1e-7
    P = np.c_[old, V @ L[ok].T * (np.sqrt(n) / ss[ok])]
    F = X @ P
    assert abs(F[:n].T @ F[:n] / n - np.eye(F.shape[1])).max() < 1e-6

    def cov(T):
        z = T - T[:n].mean(0)
        z = z - X @ U @ np.linalg.lstsq(Z, z[:n], rcond=None)[0]
        a = F[n:1408].T @ z[n:1408] / 640
        b = F[1408:].T @ z[1408:] / 640
        H = a @ b.T / max(T[:n].var(0).sum(), 1.0e-8)
        return (H + H.T) * 0.5

    A = cov(state)
    B = cov(y)

    def direction(B):
        E = np.eye(len(B))
        l, h, u, t = solve(A - (A[0, 0] - 0.01) * E, B - (B[0, 0] + 0.02) * E)
        return u, l, t

    joint, l, t = direction(B)
    perm = np.random.default_rng(seed).permutation(len(y))
    choices = [
        np.linalg.eigh(A)[1][:, -1],
        np.linalg.eigh(B)[1][:, -1],
        joint,
        direction(cov(y[perm]))[0],
    ]
    out = []
    for u in choices:
        v = w.copy()
        v[:, 2] = P @ u * sd
        out.append(v)
    return out, l, t


def run(s):
    setup(f"synth{s}")
    methods = [
        "H1",
        "replay",
        "fixed",
        "normalized",
        "state",
        "interaction",
        "joint",
        "shuffle",
    ]
    rows = []
    for world in ["rare", "frequent", "osc"]:
        jobs = list(
            product(range(s - 7540, 20, 4), [3, 4, 6], ["alias", "partial", "erased"])
        )
        for k in (3, 4, 6):
            data = []
            for seed, width, case in jobs:
                if k != width:
                    continue
                src = 87540 + seed
                x, r, h, M = sample(src, world)
                rng = np.random.default_rng(9348 + seed)
                O = observation_mixing(src)
                xp = x.copy()
                if case == "erased":
                    xp[:, 2:4] = 0
                # Known mixing inverse and radial lift are controlled diagnostic features.
                X = (xp @ O.T + rng.normal(0, 0.05, (len(x), 32))) @ O
                radial = np.exp(-np.sum((X[:, :2] - X[:, 2:4]) ** 2, axis=1) / (r * r))
                X = np.c_[X, radial]
                w = np.zeros((9, k))
                w[0, 0] = w[1, 1] = 1.0
                for j in range(2, k):
                    w[j + 2, j] = 0.3
                ref = w.copy()
                ref[8, 2] = 1
                ref[2, 2] = 0.7
                ref[3, min(k - 1, 3)] = 0.7
                if case == "partial":
                    w += 0.12 * (ref - w)
                # Repeated centered Gaussian action experiments supply the noisy response.
                target = h * rng.normal(size=(len(x), 16, 2)).var(axis=1, ddof=1).mean(
                    1, keepdims=True
                )
                centered = target - target[:768].mean(0)
                # Known one-step conditional means of the controlled dynamics.
                state = np.c_[x[:, :2] * 0.92, x[:, 2:4] @ M, x[:, 4:] * 0.2]
                if world == "osc":
                    state[:, :2] = 0.9 * x[:, :2] @ (M / 0.975).T
                Y = np.c_[x[:, :4], h, state[:, 2:4]]
                data.append(
                    (
                        X,
                        w,
                        ref,
                        centered,
                        Y,
                        state,
                        rng.normal(size=(4096, 2)),
                        seed,
                        case,
                    )
                )
            X, w, ref, y, Y, state, goal = [
                gpu(np.stack(d)) for d in list(zip(*data))[:7]
            ]
            amt = len(data)
            torch.manual_seed(87220 + k)
            W = w[:, None].repeat(1, 4, 1, 1).requires_grad_()
            for j in range(160):
                idx = (
                    torch.randint(0, 32, (4,), device="cuda")[:, None] * 64
                    + torch.arange(64, device="cuda")
                ).flatten()
                a = X[:, idx]
                out = a[:, None] @ W
                base = (
                    direct_mh_peira_energy(out.reshape(-1, 4, 64, k), horizons=(1,))
                    * 0.002
                )

                def std(x):
                    x = x - x.mean(1, keepdim=True)
                    return x / (x.square().mean(1, keepdim=True) + 1.0e-6).sqrt()

                loss = (
                    base.sum()
                    + 0.5
                    * (
                        (out[:, 1] - a @ ref).square().mean((1, 2))
                        + (out[:, 2, :, 2] - y[:, idx, 0]).square().mean(1)
                        + (std(out[:, 3, :, 2]) - std(y[:, idx, 0])).square().mean(1)
                    ).sum()
                )
                grad = torch.autograd.grad(loss, W)[0]
                with torch.no_grad():
                    W.sub_(0.05 * grad)
            alt = []
            meta = []
            for i, entry in enumerate(data):
                values, l, t = exchange(
                    cpu(X[i, :2048]).astype("d"),
                    cpu(W[i, 0]).astype("d"),
                    cpu(state[i, :2048]).astype("d"),
                    cpu(y[i, :2048]).astype("d"),
                    entry[-2],
                )
                alt.append(values)
                meta.append((l, t))
            full = torch.cat([W.detach(), gpu(np.array(alt))], 1)
            z = X[:, None] @ full
            a = torch.cat([z, torch.ones_like(z[:, :, :, :1])], -1).double()
            b = a[:, :, 2048:3072]
            v = b.transpose(-1, -2)
            attrs = torch.cat([Y, state], -1).double()
            beta = torch.linalg.solve(
                v @ b + 0.01 * torch.eye(k + 1, device="cuda"),
                v @ attrs[:, None, 2048:3072],
            )
            p = a[:, :, 3072:] @ beta
            truth = attrs[:, None, 3072:]
            measures = {}
            for name, idx in [
                ("arm", slice(0, 2)),
                ("object", slice(2, 4)),
                ("response", slice(4, 5)),
                ("state", slice(7, 15)),
            ]:
                val = truth[:, :, :, idx]
                err = (p[:, :, :, idx] - val).square().sum(-1).mean(2)
                measures[name] = cpu(1 - err / val.var(2).sum(-1).clamp_min(1.0e-8))
            cmds = gpu(list(product([-0.6, 0.0, 0.6], repeat=2)))

            def cost(h):
                return (
                    (
                        h[:, :, :, None, 5:7]
                        + 0.35 * cmds * h[:, :, :, None, 4:5].clamp(0, 1)
                        - goal[:, None, 3072:, None]
                    )
                    .square()
                    .sum(-1)
                )

            true = cost(truth).expand(-1, 8, -1, -1)
            picked = cost(p).argmin(3, keepdim=True)
            measures["regret"] = cpu(
                (true.gather(3, picked).squeeze(3) - true.min(3).values).mean(2)
            )
            for i, d in enumerate(data):
                for j, name in enumerate(methods):
                    rows.append(
                        dict(
                            world=world,
                            seed=d[-2],
                            k=k,
                            case=d[-1],
                            method=name,
                            margin=meta[i][0],
                            dual=meta[i][1],
                            **{k: v[i, j] for k, v in measures.items()},
                        )
                    )
            save(f"synthetic{s}", rows)
            print(s, world, k, len(rows), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
