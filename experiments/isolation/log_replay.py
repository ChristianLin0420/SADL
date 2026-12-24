"""Re-score the previous natural-start policy pairs with identical physical goals."""

from .identify import ROOT, OLD, E, SEEDS
from experiments.use.env import sample, advance
import numpy as np, pandas as pd


def extract():
    fields = ["audit_base", "audit_alt", "audit_ratio", "audit_j"]
    logs = [
        np.load(ROOT / f"selective/evidence/calibrators/{s}_C10.npz") for s in SEEDS
    ]
    np.savez_compressed(
        E / "historical.npz", **{k: np.stack([z[k] for z in logs]) for k in fields}
    )


def run():
    prev = np.load(E / "historical.npz")
    tab = np.load(OLD / "scarce_11200.npz")
    q = np.load(E / "scarce.npz")
    rows = []
    for i, s in enumerate(SEEDS):
        U = tab["full0"][i]
        r = tab["radius"][i]
        d = sample(s, "scarce", r, 124, 1024)
        M = d["mixing"]
        ix = np.arange(0, 128, 8)
        x = d["observations"][:, ix].reshape(-1, 32)
        start = d["states"][:, ix].reshape(-1, 8).astype(float)
        logged = d["actions"][:, ix[:, None] + np.arange(5)].reshape(-1, 5, 2)
        rng = np.random.default_rng(412400000 + s)
        angle = rng.uniform(-np.pi, np.pi, len(x))
        offset = 0.5 * np.c_[np.cos(angle), np.sin(angle)] @ U.T
        u = rng.standard_normal((len(x), 32, 5, 2))
        j = rng.integers(0, 32, len(x))
        np.testing.assert_array_equal(prev["audit_j"][i], j)
        u[np.arange(len(x)), j] = logged
        v = offset @ M[:, 2:4]
        obj = start[:, 2:4] + 0.5 * v / np.linalg.norm(v, axis=1, keepdims=True)
        noise = rng.normal(size=(5, len(x), 1, 8))
        sensor = 0.05 * rng.normal(size=(len(x), 1, 32))
        b = prev["audit_base"][i]
        a = np.where(prev["audit_ratio"][i] > 0, prev["audit_alt"][i], b)
        pair = u[np.arange(len(x))[:, None], np.stack([b, a], 1)]
        y = np.repeat(start[:, None], 2, 1)
        for t in range(5):
            y = advance(y, pair[:, :, t], r, noise[t], "scarce")

        def diff(v):
            z = np.linalg.norm(v, axis=-1)
            return z[:, 1] - z[:, 0]

        raw = y @ M.T + sensor - (x + offset)[:, None]
        actual = diff(y[:, :, 2:4] - obj[:, None])
        contact = np.linalg.norm(start[:, :2] - start[:, 2:4], axis=1) < r
        for name, V in [
            ("prior", U),
            ("quiet", q["quiet256"][i]),
            ("oracle", M[:, 2:4]),
        ]:
            val = diff(raw @ V)
            for group, mask in [
                ("all", np.ones(len(x), bool)),
                ("contact", contact),
                ("free", ~contact),
            ]:
                rows.append(
                    dict(
                        seed=s,
                        method=name,
                        group=group,
                        delta=val[mask].mean(),
                        physical=actual[mask].mean(),
                        mae=np.abs(val[mask] - actual[mask]).mean(),
                    )
                )
    df = pd.DataFrame(rows)
    reference = pd.read_csv(ROOT / "selective/evidence/bridge.csv").query(
        "model=='C10' and group=='all'"
    )
    np.testing.assert_allclose(
        df.query("method=='prior' and group=='all'").delta,
        reference.projected,
        atol=1e-10,
    )
    df.to_csv(E / "logged.csv", index=False)


if __name__ == "__main__":
    if not (E / "historical.npz").exists():
        extract()
    run()
