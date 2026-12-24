"""Descriptive uncertainty by natural root and by complete physical pair."""

from evaluate import *
from scipy.stats import beta, binomtest


def limits(k, n):
    return (
        0 if k == 0 else beta.ppf(0.025, k, n - k + 1),
        1 if k == n else beta.ppf(0.975, k + 1, n - k),
    )


def main():
    rng = np.random.default_rng(123488)
    f = pd.concat([pd.read_csv(O / f"choices{j}.csv") for j in range(3)])
    f = f[~f.train]
    a = f.pivot(
        index=["source", "root", "pose", "seed"], columns="method", values="success"
    ).reset_index()
    rows = []
    for panel, v in a.groupby("source"):
        for ref in ["host", "restricted", "existing"]:
            for method in ["extended", "observed_endpoint", "block6", "extended_iso"]:
                q = v.copy()
                q["diff"] = q[method] - q[ref]
                q = q.groupby(["seed", "root"])["diff"].mean()
                data = np.concatenate(
                    [
                        rng.choice(z.values, (10000, len(z)))
                        for _, z in q.groupby(level=0)
                    ],
                    1,
                ).mean(1)
                l, u = np.quantile(data, [0.025, 0.975])
                w, lost = (q > 0).sum(), (q < 0).sum()
                rows.append(
                    dict(
                        method=method,
                        ref=ref,
                        panel=panel,
                        n=len(q),
                        delta=q.mean(),
                        lo=l,
                        hi=u,
                        sign_p=binomtest(w, w + lost).pvalue if w + lost else 1,
                    )
                )
    pd.DataFrame(rows).to_csv(O / "intervals.csv", index=False)
    print(pd.DataFrame(rows).query("ref=='host'"))
    print(limits(29, 256))


if __name__ == "__main__":
    main()
