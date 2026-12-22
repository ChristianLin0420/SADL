"""Frozen full-bank support calculation. Run once per seed from the repo root."""

import csv, sys
from pathlib import Path
import numpy as np

D = Path("docs/mh_peira/conditional/compatibility")
Y = np.load(D / "conflict_truth.npz")["y"][..., 8].astype(bool)
radius, margin, eps = 0.25, 0.02, 1e-7


def test(d, G, features, readout_diff, pose):
    # d + A w signed margin over all unsuccessful competitors. G = A A^T.
    diag = G.diagonal()
    first = (d + radius * np.sqrt(np.maximum(0, diag))).argmin()
    lam = np.eye(1, len(d), first)[0]
    low = -np.inf
    upper = np.inf
    for t in range(35):
        q = G @ lam
        n = np.sqrt(max(q @ lam, 1e-28))
        upper = min(upper, d @ lam + radius * n)
        v = d + radius * q / n
        if v.min() > low:
            low = v.min()
            best = lam.copy()
        if low > margin + eps or upper < margin - eps:
            break
        j = v.argmin()
        # Frank-Wolfe line search over the dual simplex
        A = n * n
        B = q[j] - A
        E = max(diag[j] - A - 2 * B, 0)
        delta = d[j] - lam @ d
        l, r = 0.0, 1.0
        for _ in range(25):
            x = (l + r) / 2
            if (
                delta
                + radius * (B + x * E) / max(A + 2 * B * x + E * x * x, 1e-28) ** 0.5
                < 0
            ):
                l = x
            else:
                r = x
        lam *= 1 - l
        lam[j] += l
    if low <= margin + eps and upper >= margin - eps:
        from scipy.optimize import minimize

        def dual(x):
            v = G @ x
            n = max(v @ x, 1e-28) ** 0.5
            return d @ x + radius * n, d + radius * v / n

        res = minimize(
            dual,
            lam,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * len(d),
            constraints={
                "type": "eq",
                "fun": lambda x: x.sum() - 1,
                "jac": lambda x: np.ones_like(x),
            },
            options=dict(ftol=1e-12, maxiter=500),
        )
        x = res.x.clip(0)
        u, v = dual(x / x.sum())
        if v.min() > low:
            low = v.min()
            best = x / x.sum()
        upper = min(upper, u)
    assert low < upper + 1e-7
    if low > margin + eps:
        direction = features.T @ np.array(
            [best[pose == p] @ readout_diff[pose == p] for p in [0, 1]]
        )
        W = direction * (radius / np.linalg.norm(direction))
        gap = d + np.sum((features @ W)[pose] * readout_diff, axis=1)
        assert gap.min() > margin and abs(gap.min() - low) < 1e-6
    return low, upper, W if low > margin + eps else None


def run(s):
    M = np.load(D / f"{s}_factors.npz")
    f, z, c, m = [M[k].astype(float) for k in ("f", "z", "C", "m")]
    P = np.eye(192) - np.linalg.pinv(c) @ c
    base = m[:, None, :, 0] + z @ m[:, :, 1:].transpose(0, 2, 1)
    read = m[:, :, 1:] @ P
    w = M
    scores = np.load(D / f"{s}_conflict.npz")
    tags = ["h", "z"]
    for k, g, model in zip(tags, [f, z], ["scene_context", "zonly"]):
        post = scores[model].reshape(128, 2, 32).astype(float)
        assert np.max(np.abs(base - scores["B"])) < 2e-6
        tot = []
        candidates = []
        for i, y in enumerate(Y):
            K = np.kron(g[i] @ g[i].T, read[i] @ read[i].T)
            neg = np.where(~y.ravel())[0]
            pose = neg // 32
            idx = np.where(w["ix"] == i)[0]
            assert len(idx) == y[0].sum() * y[1].sum()
            lo = hi = -np.inf
            for j in idx:
                if w[k + "_hi"][j] < margin - eps:
                    hi = max(hi, w[k + "_hi"][j])
                    continue
                pos = np.where(pose == 0, w["a"][j], 32 + w["b"][j])
                A = K[np.ix_(pos, neg)]
                Gram = K[np.ix_(neg, neg)] + K[np.ix_(pos, pos)] - A - A.T
                d = base[i].ravel()[pos] - base[i].ravel()[neg]
                u, v, W = test(
                    d, Gram, g[i], read[i, pos % 32] - read[i, neg % 32], pose
                )
                lo, hi = max(lo, u), max(hi, v)
                if lo > margin + eps:
                    candidates.append((i, W))
                    break
            realized = (
                np.where(y, post[i], -np.inf).max(1)
                - np.where(~y, post[i], -np.inf).max(1)
            ).min()
            code = 1 if lo > margin + eps else 0 if hi < margin - eps else -1
            assert code != 0 or realized < margin
            tot.append(
                [
                    s,
                    i,
                    k,
                    code,
                    int(realized > margin),
                    int(realized > 0),
                    int(np.any(w[k + "_lo"][idx] > margin)),
                ]
            )
        print(s, k, np.unique(np.array(tot)[:, 3], return_counts=True), flush=True)
        # A feasible lower bound from one global repair applied to all scenes.
        # Privileged evaluation diagnostic only, never used in training.
        lower = []
        psi = M["psi"].astype(float)
        psi = psi / np.linalg.norm(psi, axis=1, keepdims=True)
        for i, W in candidates:
            W = W * (radius / np.linalg.norm(W))
            assert abs(W @ c.T).max() < 1.0e-9
            change = (g @ W) @ m[:, :, 1:].transpose(0, 2, 1)
            result = []
            for alpha in [1.0, 0.5, 0.0]:
                p = (
                    base
                    + change * (alpha + (1.0 - alpha) * (psi @ psi[i]))[:, None, None]
                )
                gaps = np.where(Y, p, -np.inf).max(2) - np.where(~Y, p, -np.inf).max(2)
                result.append(int((gaps.min(1) > margin + eps).sum()))
            assert min(result) >= 1
            lower.append([i, *result])
        np.savetxt(
            D / f"primal{s}_{k}.csv",
            lower,
            delimiter=",",
            fmt="%d",
            header="source,global,mixed,local",
            comments="",
        )
        yield from tot


if __name__ == "__main__":
    with open(D / f"oracle{sys.argv[1]}.csv", "w") as outf:
        out = csv.writer(outf, lineterminator="\n")
        out.writerow(
            [
                "seed",
                "scene",
                "feature",
                "feasible_1_no_0_unresolved_minus1",
                "trained_robust",
                "trained_success",
                "any_pair_feasible",
            ]
        )
        for s in [int(sys.argv[1])]:
            out.writerows(run(s))
