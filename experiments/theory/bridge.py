"""Post-design bridge. Unrestricted free rows, empirical H, population baseline."""

import json
import numpy as np
import pandas as pd
import torch
from .sample import sample, cost
from .train import E, receipt
from .pop import U, V, N, Q, A, D, h, threshold
from mh_peira_svreg.theory import moments, operator, plane


def run():
    (E / "bridge_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    rows = []
    p = 0.05
    tau = np.sqrt(-2 * np.log1p(-p))
    for seed in range(16):
        rng = np.random.default_rng(860000 + seed)
        rot = np.linalg.qr(rng.normal(size=(6, 6)))[0]
        clean = rng.normal(size=(32768, 6))
        c = np.square(clean @ Q).sum(1) <= tau**2
        train = np.random.default_rng(1692000 + seed)
        folds = [sample(train, p, 131072, rot, 0) for _ in range(2)]
        # A separate randomized U-only response experiment. Independent of main samples.
        a = rng.normal(size=(4096, 2))
        y = (0.35 * a @ U + rng.normal(size=(4096, 6))) @ rot
        arm = np.linalg.qr(y.T @ a)[0]
        random = np.linalg.qr(rng.normal(size=(6, 2)))[0]
        confounded = np.linalg.qr(rot.T @ D[:, :2])[0]
        for n in (4096, 32768, 131072):
            t, u = [moments(*(x[:n] for x in fold))[0] for fold in folds]
            H = operator(t, u)
            contact = plane(H)[0]
            for key, b in [
                ("known", rot.T @ U.T),
                ("pilot", arm),
                ("random", random),
                ("mixed", confounded),
            ]:
                off = np.linalg.qr(b, mode="complete")[0][:, 2:]
                v = off @ plane(off.T @ H @ off)[0]
                proj = b @ b.T + v @ v.T
                rows.append(
                    dict(
                        seed=seed,
                        n=n,
                        teacher=key,
                        armerror=np.linalg.norm(b @ b.T - rot.T @ U.T @ U @ rot, 2),
                        obj=np.square(proj @ rot.T @ V.T).sum() / 2,
                        arm=np.square(proj @ rot.T @ U.T).sum() / 2,
                        risk=cost(clean @ rot @ proj, contact, c, tau),
                    )
                )
    pd.DataFrame(rows).to_csv(E / "teacher.csv", index=False)
    # Batch all realisations. Rotate into the canonical frame for the population term.
    mats = []
    for seed in range(16):
        rot = np.linalg.qr(np.random.default_rng(860000 + seed).normal(size=(6, 6)))[0]
        rng = np.random.default_rng(1692000 + seed)
        folds = [sample(rng, p, 131072, rot, 0) for _ in range(2)]
        for n in (4096, 32768, 131072):
            t, u = [moments(*(x[:n] for x in fold))[0] for fold in folds]
            mat = rot @ operator(t, u) @ rot.T
            for ratio in (0, 0.5, 1, 1.5, 2):
                mats.append((seed, n, ratio, mat))
    ten = lambda x: torch.as_tensor(np.array(x), device="cuda", dtype=torch.double)
    a, d = ten(A), ten(D)
    b = ten(np.cos(0.01) * N + np.sin(0.01) * V).repeat(len(mats), 1, 1)
    hs = ten([m for s, n, r, m in mats])
    coef = ten([r * threshold for s, n, r, m in mats])
    records = []
    for step in range(2201):
        w = torch.cat([ten(U).expand(len(b), 2, 6), b], 1)
        cross = w @ a @ w.mT
        # Negative Euclidean gradient of profiled objective on the orthonormal manifold.
        g = (
            4 * cross @ w @ a
            + 2 * w @ d @ d.T
            + (0.2 / 2.1) * w @ a
            + 2 * coef[:, None, None] * (w @ hs)
        )
        g = g[:, 2:] - (g[:, 2:] @ w.mT) @ w
        if step in (0, 50, 200, 800, 2200):
            vals = (
                torch.stack(
                    (b[:, :, 2:4].square().sum((1, 2)) / 2, g.norm(dim=(1, 2))), 1
                )
                .cpu()
                .numpy()
            )
            for (s, n, r, m), (obj, grad) in zip(mats, vals):
                records.append(
                    dict(seed=s, n=n, ratio=r, step=step, obj=obj, grad=grad)
                )
        z = b + 0.2 * g
        # Two-row Gram-Schmidt retraction with positive diagonals.
        b1 = torch.nn.functional.normalize(z[:, 0], dim=-1)
        b2 = torch.nn.functional.normalize(
            z[:, 1] - b1 * (b1 * z[:, 1]).sum(-1, keepdim=True), dim=-1
        )
        b = torch.stack((b1, b2), 1)
    pd.DataFrame(records).to_csv(E / "bridge.csv", index=False)


if __name__ == "__main__":
    run()
