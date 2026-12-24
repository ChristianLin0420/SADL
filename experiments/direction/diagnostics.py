"""Supplementary calibration-anchor comparison and fitted contact readout."""

from .controlled import *

if __name__ == "__main__":
    (E / "diagnostic_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    pd.DataFrame(run("stochastic", pilot=True)).to_csv(E / "pilot.csv", index=False)
    rows = []
    for fit in ["stochastic", "pilot_stochastic"]:
        w = np.load(E / (fit + ".npz"))["encoder"].reshape(
            16, len(bs), len(names), 4, 6
        )[:, bs.index(0.402)]
        for seed, enc in enumerate(w):
            rng = np.random.default_rng(145890 + seed)
            # Independently supervised diagnostic LDA with distinct covariance per class (QDA).
            x = rng.normal(size=(131072, 6))
            y = rng.normal(size=(65536, 6))
            contact = lambda x: np.square(x @ Q).sum(1) <= -2 * np.log1p(-p)
            c, d = map(contact, (x, y))
            for key, m in zip(names, enc):
                z, r = x @ m.T, y @ m.T

                def score(mask):
                    cov = np.cov(z[mask].T) + 1e-6 * np.eye(4)
                    q = r - z[mask].mean(0)
                    return np.log(mask.mean()) - 0.5 * (
                        np.linalg.slogdet(cov)[1]
                        + np.sum((q @ np.linalg.inv(cov)) * q, 1)
                    )

                act = (score(c) - score(~c)) > np.log(0.25 / 0.75)
                rows.append(
                    dict(
                        seed=seed,
                        fit=fit,
                        method=key,
                        act=act.mean(),
                        excess=np.where(d, 0.75 * (~act), 0.25 * act).mean(),
                        arm=np.square(m @ U.T).sum() / 2,
                        obj=np.square(m @ V.T).sum() / 2,
                    )
                )
    pd.DataFrame(rows).to_csv(E / "qda.csv", index=False)
