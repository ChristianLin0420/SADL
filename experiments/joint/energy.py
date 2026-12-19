"""Descriptive maximal retained history-predicted arm energy on the design fold."""

from .geometry import SEEDS, setup, features, mapping, E, np, pd


def run():
    rows = []
    for i, s in enumerate(SEEDS):
        gen, t, _, _ = setup(i)
        fit = gen(211, 128)
        data = features(fit, t, t.data(gen(209, 128)))
        W, C, maps = mapping(data, t, s)
        h, x, y, z = data
        arm = x @ fit["mixing"][:, :2]
        B = (h @ W).T @ arm / len(h)
        for name in ["joint", "ordinary", "state", "effect", "random"]:
            P = maps[name]
            loss = np.linalg.norm((np.eye(len(P)) - P) @ B, "fro") ** 2
            energy = np.linalg.norm(B, "fro") ** 2
            rows.append(
                dict(
                    seed=s,
                    method=name,
                    retained=1 - loss / energy,
                    total=energy,
                    explained=energy / np.mean((arm**2).sum(1)),
                    moment_error=np.linalg.norm(P @ C),
                )
            )
    pd.DataFrame(rows).to_csv(E / "energy.csv", index=False)


if __name__ == "__main__":
    run()
