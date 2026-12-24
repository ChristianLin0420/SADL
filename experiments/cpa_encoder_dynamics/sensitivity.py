"""Additional statistical summaries, aggregated at the reset or training-seed level."""

from .mechanism import *


def main():
    rows = []
    for k in ["base", "replay", "learn", "direct", "shuffle", "grid"]:
        for name in ["natural", "conflict", "paired"]:
            y = np.load(O.parent / "compatibility" / f"{name}_truth.npz")["y"][..., -1]
            if y.ndim == 2:
                y = y[:, None]

            def chosen(m):
                z = np.load(O / f"score_7540_{m}_off.npz")[name].reshape(y.shape)
                return np.take_along_axis(y, z.argmax(2, keepdims=True), 2)[..., 0]

            u, v = chosen("fixed"), chosen(k)
            for tag, x in [
                ("pose", u.mean(1) - v.mean(1)),
                ("joint", u.prod(1) - v.prod(1)),
            ]:
                rows.append(
                    [k, name, tag, *interval(x), len(x), (x > 0).sum(), (x < 0).sum()]
                )
    df = pd.DataFrame(
        rows, columns="vs panel metric delta low high n better worse".split()
    )
    save(df, "cluster")
    print(df.head(6))
    # Model-level trajectories, paired pulse and endpoint measures.
    q = []
    for s in range(7540, 7544):
        for k in ["100", "101"]:
            for d in read(O / f"trajectory_{s}_{k}.json")["rows"]:
                q.append(dict(s=s, arm=k, **d))
    save(pd.DataFrame(q), "trajectory")
    logs = []
    for s in range(7540, 7544):
        for p in O.glob(f"{s}_*.json"):
            d = read(p)
            if type(d) == dict and "logs" in d:
                logs.append(
                    [
                        p.stem,
                        len(d["logs"]),
                        d.get("elapsed", d.get("seconds")),
                        d.get("peak"),
                        d.get("sha"),
                    ]
                )
    assert len(logs) == 64
    save(
        pd.DataFrame(
            sorted(logs), columns="checkpoint updates seconds peak_bytes sha".split()
        ),
        "inventory",
    )
    # Supplement exact positive initialization with random signs and amplitudes.
    A = []
    for seed in range(20):
        rng = np.random.default_rng(seed + 72100)
        for r in [0.5, 0.9, 1.0, 1.1, 2.0]:
            x = rng.normal(size=(2, 2)) * 0.001
            x[1, 1] = 0.5
            x0 = x.copy()
            for j in range(2000):
                x = x - 0.01 * ((x.prod(1) - r)[:, None] * x[:, ::-1] + x)
            for j in range(2):
                A.append([seed, r, j, *x0[j], *x[j]])
    save(
        pd.DataFrame(A, columns="seed strength retained u0 v0 u v".split()),
        "random_init",
    )
    a = pd.read_csv(O / "outcomes.csv")
    a = a[a.seed == 7540]
    print(
        a[a.arm.isin(["base_off", "fixed_off", "replay_off"])][
            [
                "arm",
                "natural",
                "frozen_natural",
                "large",
                "paired_both",
                "conflict_both",
                "conflict_robust",
            ]
        ].to_string(index=False)
    )
    print(pd.DataFrame(logs).groupby(1)[2].agg(["min", "max", "sum"]))


if __name__ == "__main__":
    main()
