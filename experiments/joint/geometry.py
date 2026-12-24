from experiments.contact.target import setup, SEEDS, folder, E as PRE
from experiments.contact.step import T, obs, select_anchor, action_history, CrossFit
from mh_peira_svreg.contact_response import predict
from mh_peira_svreg.joint import white, center, history, protect, residuals
from mh_peira_svreg.isolation import overlap
from scipy.linalg import subspace_angles
import numpy as np, torch, pandas as pd

E = PRE.parents[1] / "joint/evidence"


def bound(d, teacher, arm_floor, width):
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
    # top k nonzero eigenvalues from the smaller Gram matrix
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
    eig = np.linalg.eigvalsh(G[None] * S[:, :, None] * S[:, None, :])[:, -width:].sum(1)
    B = (eig - weights[:, 1] * ((H**2).sum() - 0.015 * H.shape[1])) / 2 - weights[
        :, 0
    ] * arm_floor
    return B.min(), B[weights[:, 1] == 0].min(), H.shape[1]


def guards(i, gen):
    x, a = obs(gen(0, 32))
    pre = T(np.load(folder / "prefix.npz")["encoder"][i])
    anchor = select_anchor(
        (x[:, 10:-1] @ pre.T)[None], action_history(a[None], 10), [11200 + i]
    )
    v = pre.T[None] @ anchor.selected
    d = gen(4, 64)
    return CrossFit(T(d["observations"])[None], v, 0.015), d, v[0].numpy()


def features(d, t, critic):
    h, x, y = history(d["observations"], d["actions"])
    src = d["observations"][:, 10:-1].reshape(-1, 32).astype(float)
    j = predict(critic[0] @ t.P, critic[-1], src @ t.P)
    a = center(np.c_[src @ t.U, j])
    return h, x, y, a / a.std(0).clip(1e-9)


def mapping(sample, t, s):
    H, X, Y, Z = sample
    B = white(H)
    C = B.T @ H.T @ Z / len(H)
    P = protect(C)
    rand = protect(np.random.default_rng(s + 6618).normal(size=C.shape))
    return (
        B,
        C,
        dict(
            ordinary=np.eye(20),
            state=protect(C[:, :2]),
            effect=protect(C[:, 2:]),
            joint=P,
            random=rand,
            none=np.zeros((20, 20)),
            shift=np.eye(20),
            old=np.eye(20),
        ),
    )


def sym(x):
    return x + x.T


def run():
    rows, cap = [], []
    mats = {}
    for case in ("scarce", "none", "always", "gain", "slow", "matched"):
        n = 128 if case == "scarce" else 48
        for i, s in enumerate(SEEDS):
            gen, t, _, r = setup(i, case)
            f, g = [t.data(gen(o, n)) for o in (209, 210)]
            sample = features(gen(211, n), t, f)
            B, C, ps = mapping(sample, t, s)
            b, c, p = mapping(features(gen(212, n), t, g), t, s)
            audit = gen(213, n)
            h, x, y, z = features(audit, t, g)
            M = audit["mixing"].astype(float)
            S = sym(x.T @ y) / len(x)
            if case == "scarce":
                _, d, v = guards(i, gen)
                for k in (3, 4):
                    ub, relax, rank = bound(d, v, 0.97, k)
                    cap.append(
                        dict(seed=s, width=k, bound=ub, relaxed=relax, protected=rank)
                    )
                mats.setdefault("noise", []).append((x.T @ x + y.T @ y) / len(x))
            for name, P in ps.items():
                hist = np.roll(h, 118, axis=0) if name == "shift" else h
                l, r = residuals(hist @ B, x, y, P)
                if name == "old":
                    Q = np.eye(32) - t.U @ t.U.T
                    l, r = x - (x - l) @ Q, y - (y - r) @ Q
                F = sym(l.T @ r) / len(x)
                if name == "old":
                    F = (
                        S
                        - Q
                        @ (
                            S
                            - sym(
                                residuals(h @ B, x, y, P)[0].T
                                @ residuals(h @ B, x, y, P)[1]
                            )
                            / len(x)
                        )
                        @ Q
                    )
                deleted = (x - l).T @ z / len(x)

                def power(V):
                    return np.trace(V.T @ (S - F) @ V) / np.trace(V.T @ S @ V)

                a = subspace_angles(B @ (np.eye(20) - P), b @ (np.eye(20) - p[name]))
                rows.append(
                    dict(
                        seed=s,
                        case=case,
                        method=name,
                        rank=np.trace(P),
                        angle=np.degrees(a.max(initial=0)),
                        fit=np.linalg.norm(P @ C),
                        deletion=np.linalg.norm(deleted),
                        state=np.linalg.norm(deleted[:, :2]),
                        effect=np.linalg.norm(deleted[:, 2:]),
                        arm=power(M[:, :2]),
                        object=power(M[:, 2:4]),
                        overlap=overlap(t.U, M[:, 2:4]),
                        arm_overlap=overlap(t.U, M[:, :2]),
                    )
                )
                if case == "scarce":
                    mats.setdefault(name, []).append(F)
        print(case, flush=True)
        pd.DataFrame(rows).to_csv(E / "geometry.csv", index=False)
        if case == "scarce":
            pd.DataFrame(cap).to_csv(E / "capacity.csv", index=False)
            np.savez_compressed(E / "moments.npz", **mats)


if __name__ == "__main__":
    run()
