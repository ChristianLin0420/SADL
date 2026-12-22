"""Complete action-bank oracle in the binary-context, one-free-direction model.
The protected coordinate is fixed. In this model |w0|+|w1| <= R is exactly
max(|w0+w1|,|w0-w1|) <= R. Thus two scalar interval searches are exact.
"""

from pathlib import Path
import numpy as np, csv

O = Path("docs/mh_peira/conditional/compatibility")


def run(seed):
    rng = np.random.default_rng(seed + 8840)
    n = 24
    ctx = np.tile([-1, 1], n // 2)
    a, b = rng.normal(0, 0.35, (2, n, 2, 32))
    y = np.zeros_like(a, bool)
    for i in range(n):
        k = i % 4 + 1
        y[i, 0, :k] = True
        y[i, 1, k : 2 * k] = True
        a[i, :, : 2 * k] = rng.normal(0.42, 0.05, (2, 2 * k))
        a[i, :, 2 * k :] = rng.normal(0.17, 0.04, (2, 32 - 2 * k))
        a[i, :, -1] = 0.49  # high-scoring unsuccessful competitor
        b[i] = rng.normal(0, 0.05, (2, 32))
        b[i][y[i]] = ctx[i] * rng.uniform(0.3, 0.9, 2 * k)
    y[0, 1] = False
    y[1, :, 0] = True
    # For every pose, decision changes only at successful/failed crossings.
    i, p, g, f = np.where(y[..., None] & ~y[:, :, None, :])
    t = (0.02 - a[i, p, g] + a[i, p, f]) / (b[i, p, g] - b[i, p, f])

    def coverage(w):
        m = a + w[:, None, None] * b
        inside = np.where(y, m, -np.inf).max(2)
        outside = np.where(y, -np.inf, m).max(2)
        return (inside - outside > 0.02).all(1)

    rows = []
    for R in [0.05, 0.15, 0.25, 0.5]:
        x = np.r_[-R, np.sort(t[np.abs(t) < R]), R]
        values = (x[1:] + x[:-1]) / 2
        valid = np.stack([coverage(np.full(n, v)) for v in values])
        individual = valid.any(0)
        for mode in ["global", "conditional"]:
            groups = (
                [np.ones(n, bool)] if mode == "global" else [ctx == j for j in [-1, 1]]
            )
            choice = np.zeros(n)
            learned = np.zeros(n)
            for sub in groups:
                choice[sub] = values[valid[:, sub].sum(1).argmax()]
                # Independently minimize the empirical squared decision hinge by
                # projected descent. Unreachable poses supply no decision signal.
                z = 0.0
                for _ in range(160):
                    q = a + b * z
                    idx = np.where(y, q, -np.inf).argmax(2)
                    neg = np.where(~y, q, -np.inf).argmax(2)
                    row = np.arange(n)[:, None]
                    col = np.arange(2)
                    slope = b[row, col, neg] - b[row, col, idx]
                    viol = 0.03 + q[row, col, neg] - q[row, col, idx]
                    pose = viol.argmax(1)
                    j = np.where(sub & y.any(2).all(1))[0]
                    grad = (
                        2 * (np.maximum(0, viol[j, pose[j]]) * slope[j, pose[j]]).mean()
                    )
                    z = np.clip(z - 0.35 * grad, -R, R)
                learned[sub] = z
            optimum = coverage(choice).sum()
            assert coverage(learned).sum() <= optimum <= individual.sum()
            rows.append(
                dict(
                    seed=seed,
                    radius=R,
                    mode=mode,
                    individual=individual.sum(),
                    optimum=optimum,
                    learned=coverage(learned).sum(),
                    scenes=n,
                )
            )
        assert rows[-1]["optimum"] >= rows[-2]["optimum"]
    return rows


if __name__ == "__main__":
    rows = sum([run(i) for i in range(20)], [])
    with (O / "exact.csv").open("w") as f:
        c = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        c.writeheader()
        c.writerows(rows)
    for k in ["global", "conditional"]:
        print(
            k,
            np.array(
                [
                    list(r.values())[3:6]
                    for r in rows
                    if r["mode"] == k and r["radius"] == 0.25
                ]
            ).mean(0),
        )
