"""Fit history contractions only on observable channels. Physical audit after selection."""

from .common import E
from experiments.joint.geometry import SEEDS, setup, guards, PRE, T, sym, overlap
from mh_peira_svreg.budget import contraction, amplitude, gain
from mh_peira_svreg.joint import history, white, protect, center
from mh_peira_svreg.selective import direct, auxiliary
import numpy as np, pandas as pd, torch, itertools
from numpy.linalg import norm

GRID = (0, 0.025, 0.05, 0.10, 0.20, 0.40, 1.0)


def unit(v):
    return center(v) / v.std(0).clip(1e-8)


def block(data, t, critic, v, W=None):
    h, x, y = history(data["observations"].astype(float), data["actions"].astype(float))
    if W is None:
        W = white(h)
    h = h @ W
    u, a, r, _ = critic
    src = data["observations"][:, 10:-1].reshape(-1, 32).astype(float)
    j = gain(u @ t.P, a, r, src @ t.P)
    z = unit(np.c_[src @ t.U, j])
    C = h.T @ z / len(x)
    B = h.T @ unit(x @ v) / len(x)
    return dict(
        h=h,
        x=x,
        y=y,
        W=W,
        C=C,
        B=B,
        z=z,
        G=h.T @ h / len(x),
        X=h.T @ x / len(x),
        Y=h.T @ y / len(x),
        S=sym(x.T @ y) / len(x),
    )


def leak(M, d):
    return np.array(
        [norm(M @ z) / max(norm(z), 1e-14) for z in (d["C"][:, :2], d["C"][:, 2:])]
    )


def reduction(M, d, f):
    B = d["B"]
    return 1 - (norm(B - d["G"] @ M @ f["B"]) / max(norm(B), 1e-12)) ** 2


def maxscale(M, f, v, cap=0.1):
    r = np.maximum(leak(M, f), leak(M, v))
    return min(1.0, float(np.min(np.array(cap) / np.maximum(r, 1e-15))))


def solve(f, v, s, full):
    C = f["C"]
    cs, cj = C[:, :2], C[:, 2:]
    I = np.eye(len(C))
    P = protect(C)
    R = protect(np.random.default_rng(s + 616).normal(size=C.shape))
    U = np.linalg.svd(C, full_matrices=False)[0]
    base = dict(scalar=I, hard=P, random=R)
    for k in range(1, 6):
        base[f"rank{k}"] = I - U[:, :k] @ U[:, :k].T
    for j in range(101):
        base[f"mix{j}"] = P + j / 100 * (I - P)

    def best(cap):
        def controls():
            yield "zero", I * 0
            for name, m in base.items():
                a = maxscale(m, f, v, cap)
                A = v["G"] @ m @ f["B"]
                a = min(a, max(0, (v["B"] * A).sum() / max(norm(A) ** 2, 1e-15)))
                yield name, a * m

        return max(controls(), key=lambda z: reduction(z[1], v, f))

    def key(m):
        return reduction(m, v, f), -leak(m, v).sum()

    best_m = I * 0
    chosen = (0.0, 0.0)
    path = []
    for caps in itertools.product(GRID if full else GRID[:4], repeat=2):
        m, gap, lower = contraction(f["B"], cs, cj, caps)
        val = leak(m, v)
        path.append((caps, m, gap, lower, amplitude(f["B"], cs, cj, caps)))
        if max(caps) <= 0.1 and max(val) <= 0.100001 and key(m) > key(best_m):
            chosen, best_m = caps, m
    name, control = best(0.1)
    exact, m2 = best(np.minimum(0.1, leak(best_m, v) + 1e-10))
    maps = dict(
        budget=best_m,
        simple=control,
        matched=m2,
        none=I * 0,
        ordinary=I,
        hard=P,
        state=protect(cs),
        effect=protect(cj),
        random=R,
        scalar=maxscale(I, f, v) * I,
        interpolate=P + maxscale(I - P, f, v) * (I - P),
    )
    return maps, path, chosen, name, exact


def audit(m, f, d, Q):
    x, y, g = f["X"], f["Y"], d["G"]
    cross = x.T @ m @ d["Y"] + d["X"].T @ m @ y - x.T @ m @ g @ m @ y
    F = d["S"] - sym(cross)

    def power(q):
        return np.trace(q.T @ (d["S"] - F) @ q) / np.trace(q.T @ d["S"] @ q)

    st, ef = leak(m, d)
    return F, dict(
        energy=reduction(m, d, f),
        state=st,
        effect=ef,
        deletion=norm(x.T @ m @ d["C"]),
        arm=power(Q[:, :2]),
        object=power(Q[:, 2:4]),
    )


def run():
    rows, grid, mats, ops, angles = [], [], {}, [], []
    for case in ["scarce", "none", "always", "gain", "slow", "matched"]:
        full = case == "scarce"
        n = 128 if full else 48
        for i, s in enumerate(SEEDS):
            gen, t, _, _ = setup(i, case)
            _, _, V = guards(i, setup(i)[0] if not full else gen)
            V = V[:, norm(V, axis=0) > 1e-8]
            a, b = [t.data(gen(o, n)) for o in (301, 302)]
            f = block(gen(303, n), t, a, V)
            v = block(gen(304, n), t, b, V, f["W"])
            maps, path, caps, ctrl, matched = solve(f, v, s, full)
            data = gen(305, n)
            d = block(data, t, b, V, f["W"])
            Q = data["mixing"].astype(float)
            if full:
                for (p, q), m, gap, lb, ceiling in path:
                    F, metrics = audit(m, f, d, Q)
                    grid.append(
                        dict(
                            seed=s,
                            p=p,
                            q=q,
                            fit=reduction(m, f, f),
                            validation=reduction(m, v, f),
                            val_s=leak(m, v)[0],
                            val_j=leak(m, v)[1],
                            gap=gap,
                            upper=1 - lb,
                            ls=ceiling,
                            **metrics,
                        )
                    )
                N = (d["x"].T @ d["x"] + d["y"].T @ d["y"]) / len(d["x"])
                mats.setdefault("noise", []).append(N)
                ops.append(maps["budget"])
                w = T(np.load(PRE / "adam.npz")["w_encoder"][i]).requires_grad_()

                def der(F):
                    return torch.autograd.grad(direct(w, T(F), T(N)), w)[0]

                un = der(d["S"])
            for name, m in maps.items():
                F, metrics = audit(m, f, d, Q)
                rows.append(
                    dict(
                        seed=s,
                        case=case,
                        method=name,
                        p=caps[0],
                        q=caps[1],
                        ctrl=ctrl,
                        matched=matched,
                        proxy_object=overlap(t.U, Q[:, 2:4]),
                        proxy_arm=overlap(t.U, Q[:, :2]),
                        fit=reduction(m, f, f),
                        validation=reduction(m, v, f),
                        val_s=leak(m, v)[0],
                        val_j=leak(m, v)[1],
                        **metrics,
                    )
                )
                if full:
                    gr = der(F)
                    mats.setdefault(name, []).append(F)
                    aux = torch.autograd.grad(auxiliary(w, T(F), T(N), T(F), T(N)), w)[
                        0
                    ]
                    angles.append(
                        dict(
                            seed=s,
                            method=name,
                            cos=float((gr * un).sum() / gr.norm() / un.norm()),
                            length=float(gr.norm()),
                            exact=float((gr - aux).abs().max()),
                        )
                    )
            print(case, s, caps, ctrl, flush=True)
        pd.DataFrame(rows).to_csv(E / "geometry.csv", index=False)
        if full:
            pd.DataFrame(grid).to_csv(E / "grid.csv", index=False)
            pd.DataFrame(angles).to_csv(E / "angles.csv", index=False)
            np.savez_compressed(E / "moments.npz", **mats)
            np.savez_compressed(E / "contractions.npz", M=ops)


if __name__ == "__main__":
    run()
