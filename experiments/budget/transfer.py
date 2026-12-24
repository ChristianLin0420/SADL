"""Post hoc transfer audit. No changes to the primary selection or model fits."""

from .geometry import *
from mh_peira_svreg.joint import protect


def run():
    records = []
    saved = np.load(E / "contractions.npz")["M"]
    for i, s in enumerate(SEEDS):
        gen, t, _, _ = setup(i)
        _, _, V = guards(i, gen)
        V = V[:, norm(V, axis=0) > 1e-8]
        a, b = [t.data(gen(o, 128)) for o in (301, 302)]
        f = block(gen(303, 128), t, a, V)
        v = block(gen(304, 128), t, b, V, f["W"])
        I = np.eye(20)

        def select(z):
            return max(z, key=lambda m: reduction(m, v, f))

        Cs = f["C"]
        pf = protect(Cs)
        ops = {"scalar": 0.1 * I, "primary": saved[i]}
        opts = {}
        for caps in itertools.product(GRID[:4], repeat=2):
            m = contraction(f["B"], Cs[:, :2], Cs[:, 2:], caps)[0]
            opts[caps] = m
        ops["raw"] = opts[(0.1, 0.1)]
        ops["rescaled"] = select([maxscale(m, f, v) * m for m in opts.values()])
        ops["union"] = select([ops["rescaled"], 0.1 * I])
        # Orthogonal projection onto the two-dimensional proxy span.
        U = np.linalg.svd(f["B"], full_matrices=False)[0]
        H = U @ U.T
        ops["span"] = maxscale(H, f, v) * H
        # Resolve the slack due to objective null directions by shrinking
        # the spectral part outside the range of B; preserve M B exactly.
        M = ops["raw"]
        L = M @ U
        small = L @ np.linalg.pinv(U.T @ L, rcond=1e-10) @ L.T
        assert norm(small @ f["B"] - M @ f["B"]) < 1e-6
        ops["shorted"] = maxscale(small, f, v) * small
        ops["interpolation"] = select(
            [
                maxscale(z, f, v) * z
                for z in [pf + j / 100 * (I - pf) for j in range(101)]
            ]
        )
        data = gen(305, 128)
        d = block(data, t, b, V, f["W"])
        for name, m in ops.items():
            _, metrics = audit(m, f, d, data["mixing"].astype(float))
            records.append(
                dict(
                    seed=s,
                    method=name,
                    fit=reduction(m, f, f),
                    op=norm(m, 2),
                    vs=leak(m, v)[0],
                    vj=leak(m, v)[1],
                    fit_s=leak(m, f)[0],
                    fit_j=leak(m, f)[1],
                    **metrics
                )
            )
    pd.DataFrame(records).to_csv(E / "transfer.csv", index=False)


if __name__ == "__main__":
    run()
