"""Post hoc frozen-head replay under identical candidate-level movement limits."""

from .transfer import (
    E,
    methods,
    simulate,
    branches,
    score,
    tasks,
    natural,
    rollout,
    np,
    pd,
)


def main():
    f = E / "confirm"
    rows = []
    for s, r in pd.read_csv(f / "radii.csv").itertuples(index=False, name=None):
        w = np.load(f / f"4_{s}.npz")
        ref = {
            k: w[k][1].astype(float) for k in ["encoder", "first", "b1", "second", "b2"]
        }
        head = {k: v[3] for k, v in np.load(f / f"heads_{s}.npz").items()}
        cal = simulate(s, "scarce", r, 512, 256)
        qa = w["teachers"][-1].T
        zcal = cal["observations"].astype(float) @ qa
        d = np.linalg.lstsq(
            np.concatenate([zcal[:, :-1], cal["actions"]], -1).reshape(-1, 4),
            zcal[:, 1:].reshape(-1, 2),
            rcond=None,
        )[0]
        norm = lambda x: np.linalg.norm(x, axis=-1)
        for panel in ["balanced", "natural"]:
            x, start, gs, goal, u, y, _, _ = (
                natural(s, r) if panel == "natural" else tasks(s, "scarce", r, 318)
            )
            base = norm(
                rollout(ref, x, u, False) - (goal[0] @ ref["encoder"].T)[:, None]
            )
            est = x[:, None] @ qa
            for command in u.transpose(2, 0, 1, 3):
                est = est @ d[:2] + command @ d[2:]
            move = norm(est - x[:, None] @ qa)
            ix = np.arange(len(x))
            b = base.argmin(1)
            allow = move <= move[ix, b, None]
            dist = norm(y[..., 2:4] - gs[0, :, None, 2:4])
            travel = norm(y[..., :2] - start[:, None, :2])
            scores = {"native": base}
            for name, constant in [("switch", False), ("constant", True)]:
                z, p = branches(head, x, u, constant)
                scores[name] = score(head, x, goal[:1], z, p, 0)[0]
            for name, cost in scores.items():
                c = np.where(allow, cost, np.inf).argmin(1)
                assert (move[ix, c] <= move[ix, b]).all()
                rows.append(
                    dict(
                        seed=s,
                        panel=panel,
                        head=name,
                        regret=(dist[ix, c] - dist.min(1)).mean(),
                        hit=(dist[ix, c] <= 0.2).mean(),
                        travel=travel[ix, c].mean(),
                        increased=(travel[ix, c] > travel[ix, b] + 1e-10).mean(),
                        eligible=allow.sum(1).mean(),
                        predicted=(move[ix, c] - move[ix, b]).mean(),
                    )
                )
    a = pd.DataFrame(rows)
    b = pd.read_csv(f / "per_seed.csv")
    for key, col in [("native", "fixed"), ("switch", "adaptive")]:
        z = b[
            (b.bank == "full")
            & (b.method == col)
            & (b["head"] == ("native" if key == "native" else "capped"))
        ]
        both = a[a["head"] == key].merge(z, on=["seed", "panel"])
        assert len(both) == 128 and np.max(abs(both.regret_x - both.regret_y)) < 1.0e-10
    a.to_csv(E / "cap_audit.csv", index=False)
    print(a.groupby(["panel", "head"]).mean().round(5).to_string())


if __name__ == "__main__":
    main()
