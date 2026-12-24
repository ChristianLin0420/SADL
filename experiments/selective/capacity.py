"""Guard-aware finite-design bound and post-hoc matched-length probes."""

import torch
import pandas as pd
import numpy as np
from .screen import (
    E,
    OLD,
    T,
    obs,
    stats,
    fit,
    legs,
    action_history,
    select_anchor,
    CrossFit,
    score,
    moments,
    sample,
    history_product,
    direct,
    moment,
)


def bound(d, teacher, arm_floor):
    # Evaluate a single scoring half with optimal intercept and any linear decoder.
    X = d["observations"][32:].reshape(-1, 32).astype(float)
    Y = d["states"][32:].reshape(-1, 8)[:, :4].astype(float)
    X = (X - X.mean(0)) / np.sqrt(len(X))
    Y = Y - Y.mean(0)
    Y /= np.linalg.norm(Y, axis=0)
    V = teacher[:, np.linalg.norm(teacher, axis=0) > 1e-8]
    Q, R = np.linalg.qr(X, mode="reduced")
    A = Q.T @ Y
    H = R @ V
    # top 3 nonzero eigenvalues from the smaller Gram matrix
    D = np.c_[A, H]
    G = D.T @ D
    weights = np.array(
        [(a, t) for a in np.linspace(0, 3, 61) for t in np.linspace(0, 4, 81)]
    )
    S = np.sqrt(
        np.c_[
            np.repeat(weights[:, 0:1], 2, 1),
            np.ones((len(weights), 2)),
            np.repeat(weights[:, 1:], H.shape[1], 1),
        ]
    )
    eig = np.linalg.eigvalsh(G[None] * S[:, :, None] * S[:, None, :])[:, -3:].sum(1)
    B = (eig - weights[:, 1] * ((H**2).sum() - 0.015 * H.shape[1])) / 2 - weights[
        :, 0
    ] * arm_floor
    return B.min(), B[weights[:, 1] == 0].min(), H.shape[1]


def main():
    torch.set_num_threads(1)
    folder = OLD / "models" / "scarce_11200_dev"
    tab = dict(np.load(OLD / "scarce_11200.npz"))
    pre = np.load(folder / "prefix.npz")["encoder"]
    w0 = np.load(folder / "C10.npz")["encoder"]
    out = []
    caps = []
    for i, r in enumerate(tab["radius"]):
        s = 11200 + i

        def gen(o, n):
            return sample(s, "scarce", r, o, n)

        x, a = obs(gen(0, 32))
        W = T(pre[i])
        anchor = select_anchor(
            (x[:, 10:-1] @ W.T)[None], action_history(a[None], 10), [s]
        )
        teacher = W.T[None] @ anchor.selected
        guard_data = gen(4, 64)
        guard = CrossFit(T(guard_data["observations"])[None], teacher, 0.015)
        for floor in [0.921891, 0.97]:
            l, u, rk = bound(guard_data, teacher[0].numpy(), floor)
            caps.append(dict(seed=s, floor=floor, constrained=l, arm_only=u, rank=rk))
        F = [fit(*obs(gen(j, 128))) for j in [101, 102]]
        b = gen(103, 64)
        S, N, G = stats(*legs(*obs(b)))
        M = history_product(G, *F)
        U = T(tab["full0"][i])
        w = T(w0[i]).requires_grad_()
        f, t = [moments(gen(j, 128), 128) for j in [104, 105]]

        def probe(v):
            return score(v.detach().numpy().T, f, t)

        base = probe(w)
        direction = {}
        for m, p in [
            ("CPA", None),
            ("estimated", U),
            ("oracle", T(b["mixing"][:, 2:4])),
            ("single", T(tab["single0"][i])),
        ]:
            grad = torch.autograd.grad(direct(w, moment(S, M, p), N), w)[0]
            direction[m] = -grad / grad.norm()
        for j in range(17):
            length = 0.003 * 2 ** (-j)
            candidates = {m: w.detach() + g * length for m, g in direction.items()}
            values = {m: probe(v) for m, v in candidates.items()}
            if all(
                float(guard.errors(v.T[None]).max()) <= 0.01500001
                and values[m][0] >= base[0] - 0.001
                for m, v in candidates.items()
            ):
                break
        else:
            raise ValueError("no feasible common length")
        for m, (arm, obj, _) in values.items():
            out.append(
                dict(
                    seed=s,
                    method=m,
                    length=length,
                    arm=arm - base[0],
                    obj=obj - base[1],
                    delta=obj - values["CPA"][1],
                )
            )
    pd.DataFrame(caps).to_csv(E / "capacity.csv", index=False)
    pd.DataFrame(out).to_csv(E / "matched.csv", index=False)
    print(
        pd.DataFrame(caps).groupby("floor").mean(),
        pd.DataFrame(out).groupby("method").mean(),
    )


if __name__ == "__main__":
    main()
