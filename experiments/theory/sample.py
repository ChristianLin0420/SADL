"""i.i.d. Gaussian controlled mechanism. Separate random orthogonal mix per seed."""

import numpy as np
import pandas as pd
from scipy.stats import ncx2
from scipy.integrate import quad
from .pop import A, U, V, Q, K
from .train import E
from mh_peira_svreg.theory import moments, operator, plane


def law(p):
    d = np.column_stack([0.35 * U.T + np.sqrt(0.35) * np.eye(6)[:, 4:], p * V.T])
    return np.linalg.cholesky(np.eye(6) - A @ A.T - d @ d.T - p * (1 - p) * K @ K.T)


def bayes(p):
    tau2 = -2 * np.log1p(-p)

    def err(t):
        q = ncx2.cdf(2 * tau2, 2, t)
        return np.exp(-t / 2) / 2 * min(0.75 * q, 0.25 * (1 - q))

    return quad(err, 0, 150, epsabs=1e-12)[0]


def sample(rng, p, n, rot, sigma):
    x = rng.normal(size=(n, 6))
    a = rng.normal(size=(n, 4))
    c = np.square(x @ Q).sum(1) <= -2 * np.log1p(-p)
    y = x @ A.T
    y[:, :2] += 0.35 * a[:, :2]
    y[:, 2:4] += c[:, None] * a[:, 2:]
    y[:, 4:] += np.sqrt(0.35) * a[:, :2]
    y += rng.normal(size=x.shape) @ law(p).T
    return (
        (x + sigma * rng.normal(size=x.shape)) @ rot,
        (y + sigma * rng.normal(size=x.shape)) @ rot,
        a,
    )


def cost(x, q, c, tau):
    select = np.square(x @ q).sum(1) <= tau * tau
    return np.where(c, 0.75 * (~select), 0.25 * select).mean()


def run():
    rows, ref = [], []
    for p in (0.01, 0.05, 0.2):
        risk = bayes(p)
        tau = np.sqrt(-2 * np.log1p(-p))
        h = 2 * ((1 - p) * np.log1p(-p)) ** 2
        for seed in range(16):
            rng = np.random.default_rng(860000 + seed)
            rot = np.linalg.qr(rng.normal(size=(6, 6)))[0]
            q = rot.T @ Q
            arm, obj = rot.T @ U.T, rot.T @ V.T
            off = np.eye(6) - arm @ arm.T
            clean = rng.normal(size=(32768, 6))
            c = np.square(clean @ Q).sum(1) <= tau**2
            uprob = ncx2.cdf(2 * tau * tau, 2, np.square(clean[:, :2]).sum(1))
            ref.append(
                dict(
                    seed=seed,
                    p=p,
                    bayes=risk,
                    empirical=np.where(
                        c, 0.75 * (uprob <= 0.25), 0.25 * (uprob > 0.25)
                    ).mean(),
                    oracle=cost(clean, Q, c, tau),
                )
            )
            for sigma in (0, 0.3):
                train = np.random.default_rng(1692000 + seed)
                test = (clean + sigma * rng.normal(size=clean.shape)) @ rot
                folds = [sample(train, p, 131072, rot, sigma) for _ in range(2)]
                for n in (512, 4096, 32768, 131072):
                    (t, f), (u, g) = [moments(*(x[:n] for x in d)) for d in folds]
                    for name, H in [
                        ("cross", operator(t, u)),
                        ("same", operator(t, t)),
                        ("pooled", operator((t + u) / 2, (t + u) / 2)),
                        ("linear", (f.T @ g + g.T @ f) / 2),
                        ("oracle", h * q @ q.T),
                    ]:
                        fit, gap = plane(H)
                        miss, _ = plane(off @ H @ off)
                        # Always enforce the constraint, including indefinite rank-deficient controls.
                        free = rot.T[:, 2:]
                        miss = free @ plane(free.T @ H @ free)[0]
                        P = arm @ arm.T + miss @ miss.T
                        err = np.linalg.norm(H - h * q @ q.T, 2)
                        rows.append(
                            dict(
                                seed=seed,
                                p=p,
                                sigma=sigma,
                                n=n,
                                method=name,
                                signal=h,
                                gap=gap,
                                ratio=err / h,
                                overlap=np.square(fit.T @ q).sum() / 2,
                                object=np.square(miss.T @ obj).sum() / 2,
                                retained=np.square(P @ q).sum() / 2,
                                bound=(
                                    min(2, 4 * (err / (h / 2 - err)) ** 2 / 2)
                                    if err < h / 2
                                    else 2
                                ),
                                risk=cost(test @ P, fit, c, tau),
                                plane_only=cost(test, fit, c, tau),
                                code_only=cost(test @ P, q, c, tau),
                                bayes=risk,
                                trace=np.trace(H),
                            )
                        )
        print(p, risk, flush=True)
    pd.DataFrame(rows).to_csv(E / "finite.csv", index=False)
    pd.DataFrame(ref).to_csv(E / "bayes.csv", index=False)


if __name__ == "__main__":
    E.mkdir(parents=True, exist_ok=True)
    run()
