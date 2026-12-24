"""Check the saved game and rule out alternatives without choosing a witness."""

from evaluate import B, O, np, pd


def test():
    rows = []
    for j in range(3):
        g = pd.read_csv(O / f"game{j}.csv").set_index("variant")
        for name, k in [
            ("existing", None),
            ("restricted", 0),
            ("extended", 1),
            ("block6", 2),
        ]:
            a = np.load(O / f"witness{j}_{name}.npz")
            x, y, M, c, p = [a[h] for h in ["diff1", "diff2", "M", "c", "p"]]
            t = g.loc[name]
            B0 = np.eye(32) + t.rho * a["cov"]
            R = np.linalg.inv(np.linalg.cholesky(B0))
            A = R @ ((x.T * p) @ x - (y.T * p) @ y) @ R.T
            lb = (c + np.sum(x @ M * x - y @ M * y, axis=1)).min()
            ub = p @ c + t.tau * max(0, np.linalg.eigvalsh(A)[-1])
            assert abs(p.sum() - 1) < 1e-7 and p.min() >= 0
            assert (
                np.linalg.eigvalsh(M)[0] >= -1e-8 and np.trace(M @ B0) <= t.tau + 1e-6
            )
            np.testing.assert_allclose([lb, ub], [t.lower, t.upper], atol=1e-6)
            if k is None:
                continue
            fit = np.load(B / f"fit{j}_{k}.npz")
            ids = fit["ids"]
            train = ids // 6 % 4 != 3
            zz = (fit["mse"] - fit["goal"][:, None]) @ R.T
            arrays = [np.load(B / f"root{i}.npz") for i in dict.fromkeys(ids)]
            d = np.concatenate(
                [
                    np.square(
                        v["pred"][:, :, -1].astype(float) - v["goal"][:, None]
                    ).sum(-1)
                    for v in arrays
                ]
            )
            d /= d[train].std()
            hits = np.concatenate([v["hits"] > 0 for v in arrays])
            for l in np.flatnonzero(train & hits.any(1) & ~hits.all(1)):
                b = np.flatnonzero(~hits[l])
                w = np.flatnonzero(hits[l])
                X = zz[l, b]
                Y = zz[l, w]
                u = (X**2).sum(1)[:, None]
                v = (Y**2).sum(1)
                gain = (
                    u - v + np.sqrt(((u + v) ** 2 - 4 * (X @ Y.T) ** 2).clip(0))
                ) / 2
                base = d[l, b, None] - d[l, w]
                best = (base + t.tau * gain).min(0).max()
                need = (
                    np.divide(
                        -base,
                        gain,
                        out=np.where(base < 0, np.inf, 0.0),
                        where=gain > 1e-12,
                    )
                    .max(0)
                    .min()
                    / t.tau
                )
                rows.append(
                    dict(
                        variant=name,
                        seed=j + 9501,
                        root=ids[l],
                        pose=int(l > 0 and ids[l] == ids[l - 1]),
                        winners=len(w),
                        bound=best,
                        min_budget_ratio=max(need, 0),
                    )
                )
    r = pd.DataFrame(rows)
    r.to_csv(O / "all_winners.csv", index=False)
    print(
        r.groupby(["variant", "seed"]).agg(
            count=("bound", "size"),
            blocked=("bound", lambda a: sum(a < 0)),
            upper=("bound", "min"),
            budget=("min_budget_ratio", "max"),
        )
    )


if __name__ == "__main__":
    test()
