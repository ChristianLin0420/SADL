"""Matched end-to-end visual fine-tuning. No state labels used."""

from .data import *
from engine import pilot_predict
from mh_peira_svreg import SVRegLoss
from mh_peira_svreg.direction import MatrixH1
from mh_peira_svreg.adaptive import fit_switch
from scipy.optimize import minimize
import pandas as pd
import random


def projection(obs, k=8):
    z = obs.reshape(-1, obs.shape[-1]).astype(float)
    mu = z.mean(0)
    q = np.linalg.eigh(np.cov(z.T))[1][:, -k:]
    return mu, q


def history(u):
    return np.concatenate([u[:, :-2], u[:, 1:-1]], -1)


def masks(obs, u):
    mu, q = projection(obs)
    h = history(u).reshape(-1, 4)
    whiten = lambda x: np.linalg.solve(np.linalg.cholesky(x.T @ x / len(x)), x.T).T
    h = whiten(h)
    z = obs - mu
    j, l = [s.reshape(-1, 192).T @ h / len(h) for s in [z[:, 2:-1], z[:, 3:]]]
    par = fit_switch(z, u, q.T)
    v = q @ par["q"].T
    # Incumbent proxies are leading directions of unconditional response off the switch plane.
    fixed = q @ par["reg"][-4:-2].T
    f = np.linalg.svd(fixed - v @ (v.T @ fixed), full_matrices=False)[0]
    raw = np.array(
        [j.T @ (np.outer(a, a) - np.outer(b, b)) @ l for a, b in zip(f.T, v.T)]
    )
    G = (raw + raw.transpose(0, 2, 1)) / 2
    eig, basis = np.linalg.eigh(G.mean(0))
    # Shared eigenbasis. Maximum aggregate and maximum minimum conditional contrast.
    w = np.array([np.diag(basis.T @ g @ basis) for g in G])
    w /= max(1.0e-12, np.abs(w).max())
    leak = np.array([np.square(basis.T @ x.T @ v).sum(1) for x in (j, l)])
    leak /= np.maximum(leak.sum(1, keepdims=True), 1.0e-15)

    def solve(ws):
        def con(a):
            return np.r_[
                2 - a[:4].sum(), 1 - 100 * leak @ a[:4] ** 2, ws @ a[:4] - a[4]
            ]

        r = minimize(
            lambda a: -a[-1],
            np.r_[np.zeros(4), -0.01],
            bounds=[(0, 1)] * 4 + [(None, None)],
            constraints=dict(type="ineq", fun=con),
            method="SLSQP",
            options={"maxiter": 500, "ftol": 1e-11},
        )
        if not r.success or con(r.x).min() < -1e-6:
            raise RuntimeError(r)
        return r.x[:4]

    out = {}
    for key, m in [
        ("H1", np.zeros(4)),
        ("spectral", solve(w.mean(0, keepdims=True))),
        ("CPA", solve(w)),
    ]:
        mask = (basis * m) @ basis.T
        out[key] = (
            mask,
            dict(
                trace=float(m.sum()),
                weak=float(min(w @ m)),
                mean=float(np.mean(w @ m)),
                leak=float(np.sqrt(max(leak @ m**2))),
                mass=float(par["mass"]),
            ),
        )
    return out


def fit(s, key, m, frames, cmd):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    net = model(s, "A").train()
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=1e-5, weight_decay=0.001
    )
    sv = SVRegLoss()
    aux = MatrixH1(192, torch.tensor(m[None], dtype=torch.float32), 96).cuda()
    rng = np.random.default_rng(s + 39411)
    order = np.concatenate([rng.permutation(512) for _ in range(3)]).reshape(96, 16)
    rows = []
    for i, ix in enumerate(order):
        x = frames[ix].reshape(-1, 224, 224, 3).permute(0, 3, 1, 2).float() / 255
        x = (
            x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        act = cmd[ix]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net.encode({"pixels": x.reshape(16, 8, 3, 224, 224)})["emb"]
            pred = pilot_predict(net, z, act)
        z = z.float()
        loss = (pred.float() - z[:, 1:]).square().mean()
        floor = sv(
            z, generator=torch.Generator(device="cuda").manual_seed(s * 1000 + i)
        )
        u = act.reshape(16, 7, 5, 2).mean(2)
        h = torch.cat([u[:, :-2], u[:, 1:-1]], -1)
        pe = aux(z[None, :, 2:], h[None]).sum()
        total = loss + floor + 0.003 * pe
        total.backward()
        g = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        rows.append(
            dict(
                seed=s,
                method=key,
                step=i + 1,
                pred=loss.item(),
                floor=floor.item(),
                aux=pe.item(),
                grad=g.item(),
                rank=(
                    float(torch.linalg.matrix_rank(z.detach().flatten(0, 1)).item())
                    if i % 16 == 0
                    else -1
                ),
            )
        )
    return net, rows


def main():
    start("tune")
    frames = np.load(R / "frames.npy", mmap_mode="r")
    cmd = np.load(R / "data.npz")["cmd"]
    rgb = torch.tensor(frames[768:1280], device="cuda")
    u = torch.tensor(
        cmd[768:1280].reshape(512, 7, 10), device="cuda", dtype=torch.float32
    )
    for s in SEEDS:
        src = R / f"{s}_A.npy"
        while not src.exists():
            time.sleep(3)
        m = masks(np.load(src)[:512], cmd[:512].mean(2))
        for key, (mask, audit) in m.items():
            prefix = f"{s}_{key}"
            if (D / (prefix + ".json")).exists():
                continue
            tic = time.time()
            net, rows = fit(s, key, mask, rgb, u)
            path = R / (prefix + ".pt")
            torch.save(net.state_dict(), path)
            z = extract(net, frames)
            np.save(R / (prefix + ".npy"), z)
            pd.DataFrame(rows).to_csv(D / (prefix + ".csv"), index=False)
            dump(
                D / (prefix + ".json"),
                dict(
                    **audit,
                    mask=mask.tolist(),
                    sha=sha(path),
                    seed=s,
                    method=key,
                    seconds=time.time() - tic,
                    peak=torch.cuda.max_memory_allocated(),
                ),
            )
            print(prefix, audit, time.time() - tic, flush=True)
            del net


if __name__ == "__main__":
    main()
