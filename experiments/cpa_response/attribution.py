"""Post hoc, read-only decomposition on the 256 test menus. No model selection."""

from figures import *


def trace():
    # Decompose the error of the fixed readout into a measured-frame residual
    # and a forecast-induced displacement. Retain their cross term.
    rows = []
    for j in range(3):
        dec = np.load(B.parent / "choice" / f"decoder{9501+j}_100.npz")
        w = dec["D"].astype(float)
        vals = [np.load(B / f"featn{j}_{k}.npz") for k in range(15)]

        def cat(key):
            return np.concatenate([a[key] for a in vals])

        ids = cat("ids")
        assert np.array_equal(ids, np.arange(j, j + 3 * len(ids), 3))
        n = len(np.arange(j, 256, 3))
        y, p, s = [cat(k)[:n, 0].astype(float) for k in ("y", "p", "state")]
        obs = np.concatenate([s[..., :4], np.sin(s[..., 4:5]), np.cos(s[..., 4:5])], -1)

        def center(v):
            return v - v.mean(1, keepdims=True)

        target = center(obs)
        residual = center(y @ w) - target
        for m in "ABCDEG":
            pred = p
            if m != "A":
                key = "D" if m == "E" else m
                d = np.load(B / f"delta{j}{key}.npz")
                pred = p + d["nat"][:n, 0] * (float(d["alpha"]) if m == "E" else 1)
            move = center((pred - y) @ w)
            for k, axis in enumerate(("pusher", "block", "angle")):
                a, b, t = [v[..., 2 * k : 2 * k + 2] for v in [residual, move, target]]
                parts = [
                    v.sum((1, 3))
                    for v in (t * t, a * a, b * b, 2 * a * b, (a + b) ** 2)
                ]
                for h, steps in enumerate((5, 15, 25)):
                    for i, r in enumerate(ids[:n]):
                        terms = [v[i, h] for v in parts]
                        rows.append([r, m, axis, steps, *terms])
    df = pd.DataFrame(
        rows,
        columns="root method axis steps signal readout forecast mixed total".split(),
    )
    q = df.groupby(["method", "axis", "steps"]).sum().drop(columns="root")
    q = q.div(q.signal, axis=0)
    np.testing.assert_allclose(q.total, q.readout + q.forecast + q.mixed)
    q["measured_r2"] = 1 - q.readout
    q["predicted_r2"] = 1 - q.total
    q = q.reset_index()
    ref = (
        pd.read_csv(O / "effects.csv")
        .query("group=='natural' and kind=='action' and axis!='latent'")
        .copy()
    )
    ref["steps"] = 5 * ref.horizon
    check = q.merge(ref, on=["method", "axis", "steps"], validate="one_to_one")
    assert len(check) == 54
    np.testing.assert_allclose(check.r2, check.predicted_r2, atol=2e-5)
    q.to_csv(O / "attribution.csv", index=False)
    print(
        q.query("steps==25 and method in ['A','D','E']").round(4).to_string(index=False)
    )
    meta = [
        [f.stem, *json.loads(f.read_text())]
        for f in sorted((B / "reset").glob("response*.json"))
    ]
    receipts = pd.DataFrame(meta, columns="task gpu uuid torch pid".split())
    print(receipts.groupby(["gpu", "uuid"]).size())
    receipts.to_csv(O / "devices.csv", index=False)


def stability():
    f, (a, b) = panels(
        "How much of the gain survives replanning?",
        "Post hoc   /   256 fixed starts   /   batch one   /   4 draws per start   /   paired 95% bootstrap intervals resample starts",
        0.45,
    )
    q = pd.read_csv(O / "replicates.csv")
    for m, c, label in [
        ("A", gray, "Host"),
        ("D", blue, "Crossed"),
        ("G", red, "Reversed"),
    ]:
        a.plot(q.draw, q[m], "o-", lw=2, ms=6, c=c, label=label)
    a.set_xticks(range(4), ["Original", "New 1", "New 2", "New 3"])
    a.set_ylabel("Successful starts out of 256")
    a.set_title("A    Same first plan, new second solve")
    a.legend(frameon=False)
    t = pd.read_csv(O / "stability.csv").query("method=='D'")
    b.axvline(0, color=gray, ls="--", lw=1)
    for i, r in enumerate(t.itertuples()):
        b.plot([100 * r.lo, 100 * r.hi], [i, i], lw=2, c=blue)
        b.plot(100 * r.delta, i, "o", ms=7, c=blue)
        b.text(100 * r.delta, i - 0.19, f"{100*r.delta:+.2f}", ha="center", fontsize=9)
    b.set_yticks(range(4), ["Host", "MSE", "Same state", "Reversed"])
    b.set_ylim(3.55, -0.55)
    b.set_title("B    Crossed CPA minus each control")
    b.set_xlabel("Mean success difference (percentage points)")
    save(f, "stability")


def examples():
    v = (
        pd.read_csv(O / "decisions.csv")
        .query("method=='distance_D'")
        .sort_values("root")
    )
    hit = pd.read_csv(O / "hits.csv").pivot(
        index="root", columns="method", values="hit"
    )
    f, ax = plt.subplots(2, 4, figsize=(10, 6))
    f.subplots_adjust(
        left=0.14, right=0.99, top=0.82, bottom=0.11, wspace=0.04, hspace=0.18
    )
    f.text(
        0.04,
        0.925,
        "The same intervention can rescue or lose a success",
        fontsize=16,
        fontweight="bold",
    )
    for i, sign in enumerate([1, -1]):
        r = v[v.success - v.original == sign].iloc[0]
        a = np.load(B / f"n{r.root}.npz")
        for j, x in enumerate(
            [a["init"], a["aim"], a["images"][r.host, -1], a["images"][r.choice, -1]]
        ):
            panel = ax[i, j]
            panel.imshow(x)
            panel.axis("off")
            if i == 0:
                panel.set_title(
                    ["Start", "Goal", "Host at 25", "Crossed at 25"][j],
                    loc="center",
                    fontsize=11,
                    pad=6,
                )
            if j >= 2:
                k = hit.loc[r.root, ["A", "distance_D"][j - 2]]
                panel.text(
                    0.5,
                    -0.09,
                    f"First hit at {k}" if k else "Miss by 50",
                    transform=panel.transAxes,
                    ha="center",
                    color=green if k else red,
                )
        f.text(
            0.035,
            0.65 - 0.38 * i,
            ["Rescue", "Loss"][i] + f"\nRoot {r.root}",
            fontweight="bold",
        )
    f.text(
        0.035,
        0.025,
        "First test ID of each outcome type   /   recorded step-25 frames   /   labels use the full 50-step rollout",
        color=gray,
        fontsize=9,
    )
    save(f, "examples")


if __name__ == "__main__":
    trace()
    stability()
    examples()
