"""Exploratory audit of deleted directions, exact moments and stale statistics."""

from .geometry import E, SEEDS, setup, mapping, features, T, PRE, np, pd, torch
from mh_peira_svreg.joint import white, residuals
from mh_peira_svreg.selective import auxiliary, direct
from scipy.linalg import subspace_angles


def run():
    mats = dict(np.load(E / "moments.npz"))
    rows = []
    for i, s in enumerate(SEEDS):
        gen, t, _, _ = setup(i)
        f, g = [t.data(gen(o, 128)) for o in (209, 210)]
        B, C, _ = mapping(features(gen(211, 128), t, f), t, s)
        b, c, _ = mapping(features(gen(212, 128), t, g), t, s)
        d = gen(213, 128)
        h, x, y, z = features(d, t, g)
        V = d["mixing"][:, :2]
        w = T(np.load(PRE / "adam.npz")["w_encoder"][i]).requires_grad_()
        energy = lambda key: torch.autograd.grad(
            direct(w, T(mats[key][i]), T(mats["noise"][i])), w
        )[0]
        h1, ordinary = energy("none"), energy("ordinary")
        for k in range(7):
            U = np.linalg.svd(C, full_matrices=False)[0][:, :k]
            P = np.eye(20) - U @ U.T
            R = np.linalg.svd(c, full_matrices=False)[0][:, :k]
            angles = np.degrees(subspace_angles(B @ U, b @ R))
            l, r = residuals(h @ B, x, y, P)

            def moments(j):
                L = l[j]
                Y = r[j]
                X = x[j]
                Z = y[j]
                return T((L.T @ Y + Y.T @ L) / len(L)), T((X.T @ X + Z.T @ Z) / len(X))

            F, N = moments(slice(None))
            for j, ix in enumerate(np.array_split(np.arange(len(x)), 16)):
                u, v = moments(ix)
                eta = 0.05 + 0.225 * (1 + np.cos(np.pi * j / 16))
                eF = u if not j else torch.lerp(eF, u, eta)
                eN = v if not j else torch.lerp(eN, v, eta)
            a = torch.autograd.grad(direct(w, F, N), w)[0]
            exact, stale = [
                torch.autograd.grad(auxiliary(w, F, N, f0, n0), w)[0]
                for f0, n0 in [(F, N), (eF, eN)]
            ]
            cosine = lambda g: float((a * g).sum() / a.norm() / g.norm())
            rows.append(
                dict(
                    seed=s,
                    removed=k,
                    angle=angles.max(initial=0),
                    arm=1 - ((l @ V) * (r @ V)).sum() / ((x @ V) * (y @ V)).sum(),
                    deleted=np.linalg.norm((x - l).T @ z) / len(x),
                    cos_h1=cosine(h1),
                    cos_ordinary=cosine(ordinary),
                    exact=float((a - exact).abs().max()),
                    ema=float((a - stale).norm() / a.norm()),
                    cos_ema=cosine(stale),
                )
            )
    pd.DataFrame(rows).to_csv(E / "stability.csv", index=False)


if __name__ == "__main__":
    run()
