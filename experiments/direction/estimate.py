"""Randomly mixed, shared-command, two-fold observable identification."""

import numpy as np
import pandas as pd
from .train import E
from .plan import beta, p
from mh_peira_svreg.direction import *
from mh_peira_svreg.theory import moments, operator, plane

U, V, F = np.split(np.eye(6), 3)
A = np.diag([0.5, 0.5, 0.8, 0.8, 0.5, 0.5])
Q = (U - V).T / np.sqrt(2)
settings = {
    "main": (0.05, 0),
    "rare": (0.01, 0),
    "frequent": (0.2, 0),
    "sensor": (0.05, 0.3),
    "absent": (0, 0),
    "constant": (1, 0),
    "gain": (0.05, 0),
    "swap": (0.05, 0),
}


def sample(rng, n, o, t, case, b=0.402, history="mixed"):
    prob, sig = settings[case]
    x = rng.normal(size=(n, 6))
    a = rng.normal(size=(n, 2))
    B = rng.normal(size=(n, 4))
    if history in ("mixed", "nuisance"):
        B[:, :2] = np.sqrt(0.4) * x[:, 4:] + np.sqrt(0.6) * B[:, :2]
    if history in ("mixed", "object"):
        B[:, 2:] = 0.5 * x[:, 2:4] + np.sqrt(0.75) * B[:, 2:]
    noiseprob = prob if prob <= 0.2 else 0.05
    D = 0.35 * U.T + noiseprob * V.T + np.sqrt(b) * F.T
    cov = np.eye(6) - A @ A.T - D @ D.T - noiseprob * (1 - noiseprob) * V.T @ V
    # Frequent stress may require smaller state coefficient. Keep drift, add independent noise.
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError("invalid noise")
    y = (
        x @ A.T
        + a @ (0.35 * U + np.sqrt(b) * F)
        + rng.normal(size=x.shape) @ np.linalg.cholesky(cov).T
    )
    radius = np.inf if prob == 1 else -2 * np.log1p(-prob)
    contact = lambda q: (np.square(x @ q).sum(1) < radius)[:, None]
    q2 = (U - F).T / np.sqrt(2)
    if case != "swap":
        y[:, 2:4] += a * contact(Q)
    if case in ("gain", "swap"):
        y[:, 4:] += a * contact(q2)
    return (
        (x + sig * rng.normal(size=x.shape)) @ o,
        (y + sig * rng.normal(size=x.shape)) @ o,
        a,
        B @ t,
    )


def get(seed, case, rows):
    rng = np.random.default_rng(305100 + seed)
    o, t = [np.linalg.qr(rng.normal(size=(k, k)))[0] for k in [6, 4]]
    true_a = o.T @ U.T
    v = projector(o.T @ V.T)
    # Independent arm-only calibration, distinct from global unconditional action response.
    cmd = rng.normal(size=(4096, 2))
    arm = np.linalg.qr((0.35 * cmd @ U + rng.normal(size=(4096, 6))).T @ cmd)[0]
    arm = o.T @ arm
    x, y, a, _ = sample(rng, 8192, o, t, case)
    fit = np.linalg.lstsq(np.c_[x, a], y, rcond=None)[0]
    samples = [
        sample(rng, 131072 if case == "main" else 32768, o, t, case) for _ in range(4)
    ]
    histories = []
    for i in range(2):
        x, y, a, B = sample(rng, 16384, o, t, case)
        histories.append((x.T @ B / len(x), y.T @ B / len(x)))
    j, l = np.mean(histories, 0)
    for n in ([4096, 32768, 131072] if case == "main" else [32768]):
        ts, fs = [], []
        for x, y, a, _ in samples:
            res = y[:n] - np.c_[x[:n], a[:n]] @ fit
            val, lin = moments(x[:n], res, a[:n])
            ts.append(val)
            fs.append(lin)
        hs = [operator(ts[i], ts[i + 1]) for i in [0, 2]]
        h = np.mean(hs, 0)
        for key, anchor in [
            ("pilot", arm),
            ("exact", true_a),
            ("biased", np.linalg.qr(arm + 0.45 * o.T @ V.T)[0]),
        ]:
            pa = projector(anchor)
            off = np.eye(6) - pa

            def split(z):
                u = off @ np.linalg.eigh(off @ z @ off)[1][:, -2:]
                u = np.linalg.qr(u)[0]
                # Eigendecompose within the complement even for indefinite estimates.
                basis = np.linalg.qr(anchor, mode="complete")[0][:, 2:]
                u, gap = plane(basis.T @ z @ basis)
                pv = projector(basis @ u)
                return off - pv, pv, gap

            pf, pv, gap = split(h)
            gs = [contrast(*pair, *split(mat)[:2]) for pair, mat in zip(histories, hs)]
            radius = np.linalg.norm(gs[0] - gs[1]) / 2
            spread = np.linalg.norm(hs[0] - hs[1], 2) / 2
            contrast_true = t.T @ np.diag([0.1, 0.1, -0.1, -0.1]) @ t
            score = contrast(j, l, pf, pv)
            mats, lower = proposals(j, l, pa, pf, pv, radius)
            mats["strict"] = safe(
                mats["raw"],
                gap=gap,
                error=np.inf,
                lower=lower,
                required=0.07914,
                anchored=False,
            )
            mats["empirical"] = safe(
                mats["raw"],
                gap=gap,
                error=spread,
                lower=lower,
                required=0.07914,
                anchored=True,
            )
            mats["oracle"] = t.T @ np.diag([1, 1, 0, 0]) @ t
            mats["H1"] = np.zeros((4, 4))
            mats["uniform"] = np.eye(4)
            mats["scalar"] = 0.5 * np.eye(4)
            rec = dict(
                seed=seed,
                case=case,
                n=n,
                anchor=key,
                gap=gap,
                spread=spread,
                radius=radius,
                arm_error=np.linalg.norm(pa - projector(true_a), 2),
                overlap=np.trace(pv @ v) / 2,
                moment=np.linalg.norm(h),
                linear=np.linalg.norm(np.mean(fs, 0)),
                lower=lower,
                gerror=np.linalg.norm(score - contrast_true),
                active=float(mats["empirical"].trace() > 1e-8),
            )
            for name, mat in mats.items():
                rec[name] = np.sum(mat * contrast_true)
            rows.append(rec)
            if key == "pilot" and n == 131072:
                np.savez(
                    E / "masks" / f"{seed}.npz",
                    **{name: t @ m @ t.T for name, m in mats.items()},
                    rotation=t,
                    anchor=arm,
                    obs=o,
                )


if __name__ == "__main__":
    (E / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(16):
        for case in settings:
            get(seed, case, rows)
        pd.DataFrame(rows).to_csv(E / "identification.csv", index=False)
        print(seed, flush=True)
