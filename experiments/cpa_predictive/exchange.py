"""Two-criterion final projection replacement using randomized, goal-free futures."""

from .cache import *
from .solver import solve
from functools import lru_cache


def t(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cuda")


def cpu(x):
    return x.cpu().numpy()


@lru_cache(maxsize=2)
def panel(tag):
    count = 1024 if tag == "fit" else 512
    paths = [R / f"bank_{tag}_{i}.npz" for i in range(0, count, 128)]
    for _ in range(600):
        if all(v.exists() for v in paths):
            break
        time.sleep(1)

    def stack(k):
        return np.concatenate([np.load(v)[k] for v in paths])

    ids = stack("id")
    src = C / "fit.npz" if tag == "fit" else R / "fresh.npz"
    assert np.array_equal(np.load(src)["id"], ids)
    y = t(stack("Y")).transpose(1, 2).reshape(count * 2, 2, 16, 2, 448)
    x = t(stack("state")).reshape(count * 2, 448)
    cmd = (
        stack("commands")
        .reshape(count, 2, 16, 5, 5, 2)
        .mean(4)[:, :, :, [0, 2, 3, 4]]
        .reshape(count, 2, 16, 8)
    )
    return x, y, cmd


def target(tag, code, mode, coeff=None):
    x, y, cmd = panel(tag)
    ix = slice(192, None) if mode == "gray" else slice(None, 192)
    y = y[:, :, :, :, ix].flatten(3)
    b = y.mean(2)
    state = torch.cat([x[:, None, ix].expand(-1, 2, -1), b], 2)
    i = y - b[:, :, None]
    if mode == "old8":
        basis = panel("fit")[2][:384].mean((0, 1)).astype("d")
        U, ss, _ = np.linalg.svd(basis - basis.mean(0), full_matrices=False)
        assert ss[7] > 1.0e-6
        i = torch.einsum("ka,nbkd->nbad", t(U[:, :8]), i)
    i = i.flatten(2)
    j = {"empty": 0, "rich": 64}.get(mode, 8)
    ctx = torch.cat([torch.ones_like(code[:, :1]), code[:, :j]], 1)
    if coeff is None:
        coeff = torch.linalg.solve(
            ctx[:768].T @ ctx[:768], ctx[:768].T @ i[:768].mean(1)
        )
    return (state, i - (ctx @ coeff)[:, None]), coeff


def choose(A, B, eps=0.01, delta=0.02):
    n = len(A)
    a = A - (A[0, 0] - eps) * np.eye(n)
    b = B - (B[0, 0] + delta) * np.eye(n)
    lo, hi, w, p = solve(a, b)
    assert hi - lo < 1e-6 and hi >= lo - 1e-8
    return (
        dict(
            lo=lo,
            hi=hi,
            p=p,
            state=w @ A @ w - A[0, 0],
            interaction=w @ B @ w - B[0, 0],
        ),
        w,
    )


def fit_matrix(g, ys):
    ans = []
    scales = []
    for y in ys:
        n = 768
        mu = y[:n].mean((0, 1))
        norm = ((y[:n, 0] - mu) * (y[:n, 1] - mu)).sum(1).mean()
        assert norm > 0
        co = g[:n].T @ (y[:n].mean(1) - mu) / n
        # Both moment blocks use geometry and reference projections fixed on the first split.
        residual = y[n:].mean(1) - mu - g[n:, :192] @ co[:192]
        left = g[n:1408].T @ residual[:640] / 640
        right = g[1408:].T @ residual[640:] / 640
        # For a donor, restore its own component since it does not belong to the kept span.
        pick = torch.arange(184, 192, device="cuda")
        candidates = torch.cat(
            [
                pick[:, None],
                torch.arange(192, g.shape[1], device="cuda")[None].expand(8, -1),
            ],
            1,
        )

        def block(x, gg):
            scale = (gg.T @ gg[:, pick] / len(gg)).T
            return (
                x[candidates] + scale.gather(1, candidates)[:, :, None] * co[pick, None]
            )

        M = block(left, g[n:1408]) @ block(right, g[1408:]).transpose(1, 2) / norm
        ans.append(cpu((M + M.transpose(1, 2)) * 0.5))
        scales.append(norm.item())
    return ans, scales


def build(s, k, g, ys, mode):
    (A, B), norm = fit_matrix(g, ys)
    attempts = [choose(a, b) for a, b in zip(A, B)]
    j = int(np.argmax([r["lo"] for r, w in attempts]))
    donor = 184 + j
    v0 = np.eye(len(A[j]))[0]
    rs, w = attempts[j]
    ws = {"original": v0, "joint": w}
    if mode == "main":
        rng = np.random.default_rng(s + 688)
        rng.permutation(1024)  # Preserve the preregistered code's random stream.
        # Shuffle entire roots within blocks, preserving their assignment.
        perm = np.r_[
            rng.permutation(384), 384 + rng.permutation(320), 704 + rng.permutation(320)
        ]
        y = ys[1].reshape(1024, 2, 2, -1)[perm].reshape(2048, 2, -1)
        (_, bad), _ = fit_matrix(g, (ys[0], y))

        def top(a):
            return np.linalg.eigh(a)[1][:, -1]

        rand = rng.normal(size=len(v0))
        rand /= np.linalg.norm(rand)
        ws.update(
            shuffle=choose(A[j], bad[j])[1],
            state=top(A[j]),
            interaction=top(B[j]),
            random=rand,
            pooled=top(A[j] + B[j]),
        )
        with np.load(R / f"{s}_{k}_fit.npz") as src:
            # Candidate direction maximizing total centered hidden-feature reconstruction.
            h = t(src["v"][:768])
            ix = [donor] + list(range(192, g.shape[1]))
            c = g[:768, ix].T @ (h - h.mean(0)) / 768
            ws["pca"] = top(cpu(c @ c.T))
    vec = []
    for name, v in ws.items():
        v = v if v[0] >= 0 else -v
        coeff = np.zeros(g.shape[1])
        coeff[donor] = v[0] - 1
        coeff[192:] = v[1:]
        vec.append(coeff)
    write(
        O / f"{s}_{k}_{mode}.json",
        dict(norm=norm, donor=donor, chosen=rs, all=[r for r, w in attempts]),
    )
    return donor, list(ws), np.stack(vec), norm


def score(g, h, ys, ts, donor, names, vec, norm):
    # Refitted OLS for all competitors. Identical retained span and readout protocol.
    dims = [j for j in range(192) if j != donor]
    one = lambda x: torch.cat([torch.ones_like(x[:, :1]), x[:, dims]], 1)
    X, Xt = one(g), one(h)
    W = t(vec).T
    v = g[:, donor, None] + g @ W
    vt = h[:, donor, None] + h @ W
    solveX = torch.linalg.solve(X.T @ X, X.T)
    beta = solveX @ v
    z = v - X @ beta
    zt = vt - Xt @ beta
    Z = z / z.square().sum(0).clamp_min(1.0e-9)
    rows = []
    for y, test, d in zip(ys, ts, norm):
        y = y.mean(1)
        ref = Xt @ (solveX @ y)
        coef = Z.T @ y

        def risk(pred):
            return ((test[:, 0] - pred) * (test[:, 1] - pred)).sum(1).reshape(
                -1, 2
            ).mean(1) / d

        vals = [risk(ref + zt[:, j, None] * coef[j]) for j in range(len(names))]
        H = torch.cat([torch.ones_like(g[:, :1]), g], 1)
        Ht = torch.cat([torch.ones_like(h[:, :1]), h], 1)
        vals.append(risk(Ht @ torch.linalg.solve(H.T @ H, H.T @ y)))
        rows.append(cpu(torch.stack(vals)))
    return dict(names=names + ["expanded"], risk=np.stack(rows))


def run(s):
    setup(f"exchange{s}")
    t0 = time.time()
    for k in ["101", "100", "A", "H"]:
        g = t(np.load(R / f"pc{s}_{k}_fit.npy"))
        for mode in ["main", "old8", "empty", "rich", "gray"]:
            ys, coeff = target("fit", g, mode)
            donor, names, vec, norm = build(s, k, g, ys, mode)
            if mode == "main":
                row = np.linalg.inv(np.load(O / f"{s}_{k}_map.npz")["U"])[donor]
                dest = O / f"proposal_{s}_{k}.npz"
                np.savez(
                    dest.with_suffix(".tmp.npz"),
                    names=names[1:],
                    delta=vec[1:],
                    row=row,
                    donor=donor,
                )
                dest.with_suffix(".tmp.npz").replace(dest)
            h = t(np.load(R / f"pc{s}_{k}_fresh.npy"))
            ts, _ = target("fresh", h, mode, coeff)
            result = score(g, h, ys, ts, donor, names, vec, norm)
            np.savez_compressed(O / f"risk_{s}_{k}_{mode}.npz", **result)
            print(
                s,
                k,
                mode,
                time.time() - t0,
                (result["risk"][:, 0] - result["risk"][:, 1]).mean(1),
                flush=True,
            )
            del ys, ts, coeff


if __name__ == "__main__":
    run(int(sys.argv[1]))
