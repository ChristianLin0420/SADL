"""Evaluate frozen linear encoders using exact aggregate least-squares statistics."""

import numpy as np
import pandas as pd
from .design import E, read
from .samples import generate, DynamicsConfig
from experiments.linear_dynamics.env import observation_mixing


def moments(d, n):
    v = np.concatenate(
        [d[k][:n].reshape(-1, j) for k, j in [("observations", 32), ("states", 8)]], 1
    ).astype(float)
    mu = v.mean(0)
    v -= mu
    return mu, v.T @ v / len(v), len(v)


def score(w, fit, test, oracle=False):
    m, C, n = fit
    u, G, _ = test
    x = w.T @ C[:32, :32] @ w
    b = w.T @ C[:32, 32:]
    d = np.diag(np.diag(x).clip(1e-16))
    beta = w @ (
        np.linalg.pinv(x) @ b if oracle else np.linalg.solve(x + 1e-3 * d / n, b)
    )
    res = np.vstack([beta, -np.eye(8)])
    err = np.diag(res.T @ G @ res) + ((u - m) @ res) ** 2
    r = 1 - err / np.diag(G)[32:]
    return [r[:2].mean(), r[2:4].mean(), r[4:].mean()]


def evaluate(case):
    root = E / "raw" / case
    base = read(root / "receipt.json")
    methods = base["methods"]
    weights = {m: np.load(root / (m + ".npz"))["encoder"] for m in methods}
    original = {m: read(root / (m + ".json"))["metrics"] for m in methods}
    rows = []
    for j, s in enumerate(base["seeds"]):

        def gen(off, n):
            return generate(
                s + off * 1000000,
                n,
                129,
                radius=original["H1"][j]["radius"],
                mixing=observation_mixing(s),
                config=DynamicsConfig(burnin=256),
            )

        train = gen(13, 256)
        replay = moments(gen(12, 256), 256)
        small = moments(gen(2, 12), 12)
        old = moments(gen(3, 12), 12)
        fits = {
            "old": small,
            **{str(n): moments(train, n) for n in (12, 64, 256)},
            "oracle": replay,
        }
        c = replay[1]
        h = c[:32, 32:36] / np.sqrt(np.diag(c)[32:36])
        gram = h.T @ np.linalg.solve(c[:32, :32], h)
        t = np.linspace(0, 4, 4001)
        f = np.sqrt(np.stack((t, t, np.ones_like(t), np.ones_like(t)), 1))
        bound = (
            np.linalg.eigvalsh(f[:, :, None] * gram * f[:, None, :])[:, 1:].sum(1) / 2
        )
        for m in methods:
            w = weights[m][j].T.astype(float)
            a, o, _ = score(w, small, old)
            diff = max(abs(a - original[m][j]["arm"]), abs(o - original[m][j]["obj"]))
            assert diff < 0.001, (s, m, diff)
            for label, fit in fits.items():
                a, o, b = score(w, fit, replay, label == "oracle")
                slack = (bound - t * a).min() - o
                assert slack >= -1e-8
                rows.append(
                    dict(
                        method=m,
                        seed=s,
                        fit=label,
                        arm=a,
                        obj=o,
                        noise=b,
                        slack=slack,
                        check=diff,
                        joint=int(min(a, o) >= 0.7),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(E / "audit.csv", index=False)
    print(df.groupby(["method", "fit"])["obj"].mean().unstack().round(4), df.check.max())


if __name__ == "__main__":
    evaluate("scarce")
