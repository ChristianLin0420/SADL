"""Post hoc source-specific feasibility, without reselection or scoring a new policy."""

from evaluate import *
from margin import game


def run(j):
    g = pd.read_csv(O / f"game{j}.csv").set_index("variant")
    out = []
    for name in ["extended", "restricted"]:
        a = np.load(O / f"witness{j}_{name}.npz")
        t = g.loc[name]
        R = np.linalg.inv(np.linalg.cholesky(np.eye(32) + t.rho * a["cov"]))

        def inner(x):
            z = x @ R.T
            return z[:, :, None] * z[:, None, :]

        D = inner(a["diff1"]) - inner(a["diff2"])
        for panel, ix in [("natural", a["rows"] < 256), ("paired", a["rows"] >= 256)]:
            _, _, l, u, n = game(a["c"][ix], D[ix], t.tau)
            out.append(
                dict(
                    variant=name,
                    panel=panel,
                    seed=j + 9501,
                    n=ix.sum(),
                    lower=l,
                    upper=u,
                    dual_mass=a["p"][ix].sum(),
                )
            )
    pd.DataFrame(out).to_csv(O / f"strata{j}.csv", index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]))
