from .aux import *
import csv


def metric(X, Y, N, n, shuf):
    def scale(a):
        return (a - a[:n].mean(0)) / a[:n].std(0).clamp_min(1e-5)

    def residual(a, y):
        a = scale(a)
        b = torch.linalg.solve(
            a[:n].T @ a[:n] + (0.01 * n) * torch.eye(a.size(1), device="cuda"),
            a[:n].T @ y[:n],
        )
        return ((y[n:] - a[n:] @ b) ** 2).mean()

    y = scale(Y)
    v = residual(N, y)
    return [float(1 - residual(torch.cat([N, z], 1), y) / v) for z in [X, X[shuf]]]


def labels(d, idx):
    # Last successor. History excludes the current action.
    t = idx + 35
    y = d.x[t]
    a = (d.actions(idx) - mean) / std
    phase = (t - d.start[t]) / d.l[d.ep[t]]
    return torch.tensor(
        np.c_[
            y[:, :4],
            np.sin(y[:, 4]),
            np.cos(y[:, 4]),
            phase,
            phase**2,
            a[:, :35].reshape(len(t), -1),
        ],
        device="cuda",
        dtype=torch.double,
    )


def readings(Z, y, n):
    info = {}
    gen = torch.Generator(device="cuda").manual_seed(772)
    shuf = torch.cat(
        [
            torch.randperm(n, generator=gen, device="cuda"),
            n + torch.randperm(len(y) - n, generator=gen, device="cuda"),
        ]
    )
    for key, x in Z.items():
        X = x.double()
        v = torch.linalg.svdvals(X - X.mean(0)) ** 2
        p = v / v.sum().clamp_min(1e-20)
        info[key + "_rank"] = float(torch.exp(-(p * p.clamp_min(1e-20).log()).sum()))
        info[key + "_top"] = float(p[0])
        std = (X - X[:n].mean(0)) / X[:n].std(0).clamp_min(1e-6)
        R = torch.randn(X.shape[1], 256, generator=gen, device="cuda", dtype=X.dtype)
        relu = (std @ R).relu()
        for tag, signal, other in [
            ("arm", y[:, :2], y[:, 2:6]),
            ("block", y[:, 2:6], y[:, :2]),
        ]:
            N = torch.cat([other, y[:, 6:]], 1)
            k = key + "_" + tag
            info[k], info[k + "_null"] = metric(X, signal, N, n, shuf)
            info[k + "_rf"] = metric(torch.cat([X, relu], 1), signal, N, n, shuf)[0]
    return info


@torch.no_grad()
def run(name, markers):
    receive("probe_" + name)
    torch.cuda.set_per_process_memory_fraction(0.19)
    d = Data()
    m = model(9530).eval()
    ids = np.r_[d.probe, d.val]
    idx = d.offset[ids] + np.random.default_rng(9530).integers(d.l[ids] - 39)
    assert not np.intersect1d(d.train, ids).size
    y = labels(d, idx)
    n = len(d.probe)
    folder = T / "models" / name
    out = T / "probes"
    out.mkdir(exist_ok=True)
    aux = Auxiliary(d)
    for it in markers:
        dest = out / f"{name}_{it}.json"
        if dest.exists():
            continue
        src = folder / f"m{it}.pt"
        if not src.exists():
            continue
        m.load_state_dict(torch.load(src, map_location="cpu", weights_only=True))
        rows = []
        for k in range(0, len(idx), 32):
            x, a, ix = get(batch(d, idx[k : k + 32]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = m.encode(dict(pixels=x))
                z = v["emb"]
                pred = pilot_predict(m, z, a[:, 1:8])
            h = v["h_cls"].reshape(len(ix), 8, -1)
            f = aux.inputs(x, a, ix)[0]
            rows.append([t[:, -1].float().clone() for t in (h, z, pred, f)])
        Z = dict(zip(["enc", "code", "pred", "ref"], map(torch.cat, zip(*rows))))
        info = readings(Z, y, n)
        info.update(fit=n, test=len(ids) - n, step=int(it), name=name)
        print(name, it, info["code_arm"], info["code_block"], info["ref_block"])
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, allow_nan=False))
        tmp.replace(dest)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or [0, 2, 5, 10, 20, 40, 60, 80, 100])
