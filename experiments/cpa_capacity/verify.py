"""Independent NumPy reconstruction. Check each dual certificate and matching."""

from analyze import *


def verify(s):
    y = get("conflict")["y"][..., 8]
    out = np.load(O / f"{s}_scores.npz")
    raw = np.load(O / f"{s}_factors.npz")
    cert = np.load(O / f"{s}_witness.npz")
    m = raw["m"].astype(float)
    z = raw["z"].astype(float)
    f = raw["f"].astype(float)
    c = raw["C"].astype(float)
    assert np.linalg.matrix_rank(c) == 16
    proj = np.eye(192) - np.linalg.pinv(c) @ c
    i, a, b = np.where(pairs(y))
    for var, key in [(i, "ix"), (a, "a"), (b, "b")]:
        np.testing.assert_array_equal(var, cert[key])
    vec = m[i, a] - m[i, b]
    q = vec[:, 0:1] + (z[i] * vec[:, None, 1:]).sum(2)
    readout = vec[:, 1:] @ proj
    rows = []
    for src, h, model, update in [("h", f, "CPA", "W"), ("z", z, "zonly", "Z")]:
        v = raw[update].astype(float)
        assert np.linalg.norm(v) <= 0.25001 and abs(v @ c.T).max() < 1.0e-6
        t = cert[src + "_t"]
        assert (t >= 0).all() and (t <= 1).all()
        direction = t[:, None] * h[i, 0] - (1 - t[:, None]) * h[i, 1]
        bias = t * q[:, 0] - (1 - t) * q[:, 1]
        norm = np.linalg.norm(direction, axis=1) * np.linalg.norm(readout, axis=1)
        ub = bias + 0.25 * norm
        # Reconstruct the primal optimizer without materializing 2507 large matrices.
        gain = (h[i] * direction[:, None]).sum(-1) * (
            0.25 * (readout**2).sum(1) / norm.clip(1.0e-15)
        )[:, None]
        lower = np.minimum((q + gain)[:, 0], -(q + gain)[:, 1])
        np.testing.assert_allclose(lower, cert[src + "_lo"], atol=1.0e-6)
        np.testing.assert_allclose(ub, cert[src + "_hi"], atol=1.0e-6)
        assert abs(ub - lower).max() < 1.0e-6
        good = lower > 0.02000001
        assert np.array_equal(good, ub > 0.02)
        edges = cert[src + "_edges"]
        assert len(np.unique(edges)) == edges.size and good[edges].all()
        j, k = edges.T
        cross = (direction[j] * direction[k]).sum(1) * (readout[j] * readout[k]).sum(1)
        ub2 = (
            bias[j]
            + bias[k]
            + 0.25 * np.sqrt((norm[j] ** 2 + norm[k] ** 2 + 2 * cross).clip(0))
        ) / 2
        assert (ub2 < 0.02).all()
        np.testing.assert_allclose(ub2, cert[src + "_upper2"], atol=1.0e-6)
        deployed = out[model + "_conflict"].reshape(-1, 2, 32)
        margins = np.minimum(
            deployed[i, 0, a] - deployed[i, 0, b], deployed[i, 1, b] - deployed[i, 1, a]
        )
        np.testing.assert_allclose(margins, cert[src + "_post"], atol=2.0e-6)
        both = margins > 0.02
        assert not (both[j] & both[k]).any() and not both[~good].any()
        post = np.minimum(
            (q + ((h[i] @ v) * readout[:, None]).sum(2))[:, 0],
            -(q + ((h[i] @ v) * readout[:, None]).sum(2))[:, 1],
        )
        np.testing.assert_allclose(post, margins, atol=2.0e-6)
        rows.append(
            dict(
                seed=s,
                source=src,
                comparisons=len(i),
                individual=good.sum(),
                excluded=len(j),
                ceiling=good.sum() - len(j),
                actual=both.sum(),
                baseline=(cert["prior"] > 0.02).sum(),
                unique=(
                    good & (cert[("z" if src == "h" else "h") + "_hi"] <= 0.02)
                ).sum(),
                rms=np.sqrt(((h @ v) ** 2).mean()),
                gap=abs(ub - lower).max(),
                constraint=abs(v @ c.T).max(),
            )
        )
    return rows


def main():
    checks = []
    transfer = []
    rep = []
    pair = []
    for s in list(range(7520, 7524)) + list(range(7530, 7534)):
        if not (O / f"{s}_factors.npz").exists():
            continue
        checks += verify(s)
        v = read(f"{s}_replay.json")
        assert len(v) == 78 and max(x[0] for x in v.values()) < 1.0e-5
        rep.append(
            dict(
                seed=s,
                max_error=max(x[0] for x in v.values()),
                choices_changed=sum(x[1] for x in v.values()),
            )
        )
        extra = np.load(O / f"{s}_random.npz")
        truth = get("natural")["outcomes"][:, 32:, 9]
        for k in extra.files:
            transfer.append(
                dict(seed=s, method=k, success=chosen(truth, extra[k]).mean())
            )
        for tag in ["old", "dev"]:
            r = rows(f"{s}_{tag}_cert")
            for protect in ["1", "0"]:
                for source in ["h", "z"]:
                    for R in [0.025, 0.1, 0.25, 1]:
                        v = [
                            t
                            for t in r
                            if t["protected"] == protect
                            and t["source"] == source
                            and float(t["budget"]) == R
                        ]
                        assert (
                            max(abs(float(t["upper"]) - float(t["lower"])) for t in v)
                            < 1.0e-6
                        )
                        pair.append(
                            dict(
                                seed=s,
                                panel=tag,
                                protected=protect,
                                source=source,
                                budget=R,
                                n=len(v),
                                rate=np.mean([float(t["lower"]) > 0.02 for t in v]),
                            )
                        )
    tab("bounds", checks)
    tab("random", transfer)
    tab("replay", rep)
    tab("budget", pair)
    print(len(checks), "sets verified")
    for l in [7520, 7530]:
        for source in ["h", "z"]:
            r = [p for p in checks if l <= p["seed"] < l + 4 and p["source"] == source]
            if r:
                print(
                    l,
                    source,
                    {
                        k: round(float(np.mean([p[k] for p in r])), 6)
                        for k in r[0]
                        if k != "source"
                    },
                )


if __name__ == "__main__":
    main()
