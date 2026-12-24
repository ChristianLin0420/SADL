"""Fold-local standardized ridge, spectral and physical diagnostics."""

import numpy as np, os, json, csv
from pathlib import Path

B = Path(os.environ["B"])


def standard(x, n):
    return (x - x[:n].mean(0)) / x[:n].std(0).clip(1e-6)


def fit(x, y, n):
    return np.linalg.solve(
        x[:n].T @ x[:n] + 0.01 * n * np.eye(x.shape[1]), x[:n].T @ y[:n]
    )


def res(y, x, n):
    return y - x @ fit(x, y, n)


def measure(a, y, n):
    X = standard(a.astype(float), n)
    Y = standard(y, n)
    w, V = np.linalg.eigh(X[:n].T @ X[:n] / n)
    W = V / np.sqrt(w.clip(0) + 0.01)
    H = X @ W
    F = []
    C = []
    scores = {}
    for name, A, N in [
        ("arm", Y[:, :2], Y[:, 2:]),
        ("obj", Y[:, 2:6], np.c_[Y[:, :2], Y[:, 6:]]),
    ]:
        r = res(A, N, n)
        h = res(H, N, n)
        U = np.linalg.qr(fit(h, r, n))[0]
        F.append(U)
        v = np.linalg.svd(
            np.linalg.qr(h[n:] @ U)[0].T @ np.linalg.qr(r[n:])[0], compute_uv=False
        )
        scores[name + "_cca"] = float(v.mean())
        for cont, L in [("phase", Y[:, 6:8]), ("actions", Y[:, 8:]), ("other", N)]:
            scores[name + "_" + cont] = float(
                1 - np.square(res(A, L, n)[n:]).mean() / np.square(A[n:]).mean()
            )
        # Compare conditional prediction with randomized feature and constant-background nulls.
        scores[name + "_random"] = float(
            1
            - np.square(
                res(
                    r,
                    h
                    @ np.linalg.qr(np.random.default_rng(673).normal(size=U.shape))[0],
                    n,
                )[n:]
            ).mean()
            / np.square(r[n:]).mean()
        )
    ang = np.degrees(
        np.arccos(np.linalg.svd(F[0].T @ F[1], compute_uv=False).clip(-1, 1))
    )
    scores.update(min_angle=float(ang.min()), max_angle=float(ang.max()))
    return scores, W, F, w[::-1]


def main():
    rows = []
    spectra = []
    for f in sorted(B.glob("latent*.npz")):
        a = np.load(f)
        n = int(a["fit"])
        y = a["y"]
        scores = json.loads(f.with_suffix(".json").read_text())
        s, k = map(int, f.stem[6:].split("_"))
        for key in a.files[:-4]:
            g, W, F, w = measure(a[key], y, n)
            row = dict(seed=s, step=k, layer=key, **g)
            row.update(
                {
                    z[len(key) + 1 :]: x
                    for z, x in scores.items()
                    if z.startswith(key + "_")
                }
            )
            rows.append(row)
            spectra.append(w)
            if key == "code":
                X = a[key].astype(float)
                v = X[:n]
                mu = v.mean(0)
                sd = v.std(0).clip(1e-6)
                labels = y[:, :6]
                D = fit((X - mu) / sd, labels - labels[:n].mean(0), n) / sd[:, None]
                np.savez(
                    B / f"decoder{s}_{k}.npz",
                    D=D,
                    c=labels[:n].mean(0) - mu @ D,
                    W=W / sd[:, None],
                    arm=F[0],
                    obj=F[1],
                )
        print(s, k)
    with open(B / "geometry.csv", "w") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.save(B / "spectra.npy", spectra)


if __name__ == "__main__":
    main()
