"""Optimize the decomposition inequality separately from the contraction solver."""

from .geometry import SEEDS, setup, guards, block, E, norm, np, pd
from mh_peira_svreg.budget import amplitude


def certify(B, C, cap=0.1):
    # Normalize B and each constraint block. Use PDHG for
    # min ||B-CW||_F + cap * sum ||W_i||_op.
    B = B / norm(B)
    C = np.column_stack([v / norm(v) for v in (C[:, :2], C[:, 2:])])
    h = 0.99 / norm(C, 2)
    W = np.zeros((6, B.shape[1]))
    X = W.copy()
    Y = np.zeros_like(B)
    lower, upper = 0.0, 1.0
    for i in range(10000):
        Y = Y + h * (B - C @ X)
        Y /= max(1.0, norm(Y))
        Z = W + h * C.T @ Y
        for j in [slice(0, 2), slice(2, 6)]:
            u, s, v = np.linalg.svd(Z[j], full_matrices=False)
            # Proximal map of spectral norm via nuclear-ball projection.
            theta = max(0.0, max((s.cumsum() - cap * h) / np.arange(1, len(s) + 1)))
            Z[j] = (u * np.minimum(s, theta)) @ v
        X, W = 2 * Z - W, Z
        if i % 25 == 0:
            val = norm(B - C @ W) + cap * (norm(W[:2], 2) + norm(W[2:], 2))
            dual = C.T @ Y
            scale = max(1.0, norm(dual[:2], "nuc") / cap, norm(dual[2:], "nuc") / cap)
            lower = max(lower, float((Y * B).sum()) / scale)
            upper = min(upper, val)
            if upper - lower < 1e-6:
                break
    assert -1e-8 <= upper - lower < 1e-4
    return 1 - (1 - upper) ** 2, upper - lower, i + 1


def run():
    rows = []
    for i, s in enumerate(SEEDS):
        gen, t, _, _ = setup(i)
        _, _, V = guards(i, gen)
        f = block(gen(303, 128), t, t.data(gen(301, 128)), V[:, norm(V, axis=0) > 1e-8])
        B, C = f["B"], f["C"]
        a, gap, steps = certify(B, C)
        rows.append(
            dict(
                seed=s,
                optimized=a,
                gap=gap,
                steps=steps,
                ls=amplitude(B, C[:, :2], C[:, 2:], (0.1, 0.1)),
            )
        )
    df = pd.DataFrame(rows)
    print(df.describe())
    df.to_csv(E / "certificate.csv", index=False)


if __name__ == "__main__":
    run()
