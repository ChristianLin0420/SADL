"""Post-screen controls. These measurements never change launch or policy selection."""

from .identify import E, OLD, SEEDS, simulate
from mh_peira_svreg.isolation import estimate, subspace, overlap
from experiments.use.replay import tasks
from experiments.use.env import advance
import pandas as pd, numpy as np
from scipy.stats import binomtest


def run():
    tab = np.load(OLD / "scarce_11200.npz")
    new = np.load(E / "scarce.npz")
    out = []
    for i, s in enumerate(SEEDS):
        r = tab["radius"][i]
        gen = lambda j, n: simulate(s, "scarce", r, j, n)
        d = gen(140, 64)
        V = subspace(d["observations"], d["actions"])
        M = d["mixing"].astype(float)
        # One-sided post-hoc control. Same span without the fourth moment.
        old = lambda k: new[k + "256"][i]
        q = lambda A: np.linalg.qr(A)[0]
        bases = dict(
            quiet=old("quiet"),
            full=old("full"),
            single=old("single"),
            raw=old("raw"),
            random4=q(V @ V.T @ old("random")),
            full4=q(V @ V.T @ old("full")),
            single4=q(V @ V.T @ old("single")),
        )
        f = gen(141, 256)
        x, a = f["observations"], f["actions"]
        u = np.diff(x.astype(float) @ V, axis=1).reshape(-1, 4)
        act = a.reshape(-1, 2).astype(float)
        z = u - act @ np.linalg.lstsq(act, u, rcond=None)[0]
        bases["variance4"] = V @ np.linalg.eigh(z.T @ z)[1][:, -2:]
        B = V.T @ M[:, 2:4] * 0.35
        p = gen(147, 512)["contacts"].mean()
        G = p * (1 - p) * B @ B.T
        gamma = np.linalg.eigvalsh(G)[-2]
        # Exact average over two perpendicular length-.50 displacements.
        for label, v in bases.items():
            for name, F in {
                "arm": M[:, :2],
                "object": M[:, 2:4],
                "background": M[:, 4:],
                "contact": (M[:, :2] + M[:, 2:4]) / np.sqrt(2),
            }.items():
                delta = 0.5 * F.T
                changed = (x[0, : len(delta)].astype(float) + delta) @ v
                base = x[0, : len(delta)].astype(float) @ v
                out.append(
                    dict(
                        seed=s,
                        method=label,
                        intervention=name,
                        energy=np.square(changed - base).sum(1).mean() / 0.25,
                    )
                )
        for n in [256, 1024]:
            err = np.linalg.norm(new["G" + str(n)][i, 0, 0] - G, 2)
            print(s, n, round(err / gamma, 4), flush=True)
            for row in out[-len(bases) * 4 :]:
                row["relative" + str(n)] = err / gamma
    pd.DataFrame(out).to_csv(E / "interventions.csv", index=False)


def paths():
    d = pd.read_csv(E / "archive/actions.csv.gz")
    g = d.query(
        "panel=='balanced' and model=='C10' and method=='short' and task<32"
    ).sort_values(["seed", "task"])
    rows = []
    for win in [True, False]:
        v = g[((g.distance <= 0.2) == win) & ((g.baseline <= 0.2) != win)].iloc[0]
        s = int(v.seed)
        idx = int(v.task)
        r = np.load(OLD / "scarce_11200.npz")["radius"][s - 11200]
        x, start, gs, goal, u, y, M, fn = tasks(s, "scarce", r, 171)
        rng = np.random.default_rng(s + 172000000)
        f = simulate(s, "scarce", r, 171, 32)["states"].reshape(-1, 8)
        gap = np.linalg.norm(f[:, :2] - f[:, 2:4], axis=1) - r
        for mask in (gap < 0, (gap >= 0) & (gap < 0.25), gap >= 0.25):
            pool = np.flatnonzero(mask)
            rng.choice(pool, 32, replace=len(pool) < 32)
        rng.uniform(-np.pi, np.pi, 96)
        rng.normal(size=x.shape)
        np.testing.assert_array_equal(rng.normal(size=u.shape), u)
        states = [np.repeat(start[:, None], 32, axis=1)]
        for j in range(5):
            states.append(
                advance(
                    states[-1], u[:, :, j], r, rng.normal(size=(96, 1, 8)), "scarce"
                )
            )
        np.testing.assert_allclose(states[-1], y)
        for method in ["whole", "short"]:
            z = d[
                (d.panel == "balanced")
                & (d.seed == s)
                & (d.task == idx)
                & (d.model == "C10")
                & (d.method == method)
            ].iloc[0]
            for j, t in enumerate(np.array(states)[:, idx, int(z.action)]):
                rows.append(
                    dict(
                        win=win,
                        seed=s,
                        task=idx,
                        method=method,
                        step=j,
                        armx=t[0],
                        army=t[1],
                        objx=t[2],
                        objy=t[3],
                        gx=gs[0, idx, 2],
                        gy=gs[0, idx, 3],
                        distance=z.distance,
                    )
                )
    pd.DataFrame(rows).to_csv(E / "paths.csv", index=False)


if __name__ == "__main__":
    run()
    paths()
