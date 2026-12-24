"""Exploratory train-only probe. Never used to change any policy or pass condition."""

from figures import *


def center(x):
    return x - x.mean(1, keepdims=True)


def run():
    rows = []
    for j in range(3):
        data = [np.load(B / f"featn{j}_{k}.npz") for k in range(57)]

        def cat(k):
            return np.concatenate([a[k] for a in data])

        ids = cat("ids")
        assert np.array_equal(ids, np.arange(j, 1024, 3))
        tr = ids >= 544
        te = ids < 256
        y, p, s = [cat(k)[:, 0].astype(float) for k in ("y", "p", "state")]
        target = center(
            np.concatenate([s[..., :4], np.sin(s[..., 4:5]), np.cos(s[..., 4:5])], -1)
        )
        for h, steps in enumerate((5, 15, 25)):
            x = center(y[tr, :, h]).reshape(-1, 192)
            t = target[tr, :, h].reshape(-1, 6)
            gram = x.T @ x
            W = np.linalg.solve(
                gram + 0.1 * np.trace(gram) / 192 * np.eye(192), x.T @ t
            )
            for m in ["Measured", "A", "B", "C", "D", "E", "G"]:
                pred = y[te, :, h] if m == "Measured" else p[te, :, h]
                if m not in ("Measured", "A"):
                    key = "D" if m == "E" else m
                    d = np.load(B / f"delta{j}{key}.npz")
                    pred = pred + d["nat"][te, 0, :, h] * (
                        float(d["alpha"]) if m == "E" else 1
                    )
                err = center(pred) @ W - target[te, :, h]
                for a, axis in enumerate(["pusher", "block", "angle"]):
                    sl = slice(2 * a, 2 * a + 2)
                    for i, r in enumerate(ids[te]):
                        rows.append(
                            [
                                r,
                                m,
                                steps,
                                axis,
                                (err[i, :, sl] ** 2).sum(),
                                (target[r // 3, :, h, sl] ** 2).sum(),
                            ]
                        )
    q = pd.DataFrame(rows, columns="root method steps axis err signal".split())
    v = q.groupby(["method", "steps", "axis"])[["err", "signal"]].sum()
    v["r2"] = 1 - v.err / v.signal
    v = v.reset_index()
    v.to_csv(O / "probe.csv", index=False)
    print(v.query("steps==25").pivot(index="method", columns="axis", values="r2"))
    f, (a, b) = panels(
        "Can the visual code resolve what an action changes?",
        "Post hoc   /   480 training starts   /   256 test starts   /   identical linear probe on measured and forecast codes   /   16 commands",
    )
    for ax, axis, title in [
        (a, "block", "A    Block position"),
        (b, "angle", "B    Block rotation"),
    ]:
        for m, c, l in [
            ("Measured", green, "Measured frame"),
            ("A", gray, "Host forecast"),
            ("D", blue, "Crossed forecast"),
        ]:
            g = v[(v.method == m) & (v.axis == axis)]
            ax.plot(g.steps, g.r2, "o-", label=l, c=c, lw=2)
        ax.set_title(title)
        ax.set_xticks([5, 15, 25])
        ax.set_xlabel("Simulator steps")
        ax.set_ylabel("Within-start action effect R²")
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylim(min(-0.05, ax.get_ylim()[0] - 0.05), 1)
    a.legend(loc="lower right", frameon=False)
    save(f, "probe")


if __name__ == "__main__":
    run()
