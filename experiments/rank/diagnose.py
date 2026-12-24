"""Post-screen diagnostic, no changes to the primary scoring policy."""

import numpy as np
import pandas as pd
from .evaluate import score
from .screen import E, tasks, distance
from experiments.use.replay import capacity
from experiments.use.env import advance
from experiments.use.targets import ROOT
from experiments.use.env import sample


def contrast(v):
    return v - v.mean(1, keepdims=True)


def main():
    src = E / "models" / "scarce_11200_dev"
    weights = {
        m: dict(np.load(src / (m + ".npz")))
        for m in ["CS", "HS", "CD", "HD", "CStop", "CShift", "CHist"]
    }
    data = dict(np.load(E / "scarce_11200.npz"))
    rows = []
    pathrows = []
    caps = []
    bins = []
    obs = pd.read_csv(E / "scarce_11200_dev.csv")
    for i, r in enumerate(data["radius"]):
        s = 11200 + i
        x, start, gs, goal, u, y, M, paths = tasks(s, "scarce", r)
        idx = np.arange(96)
        physical = distance(y[:, :, 2:4], gs[0, :, 2:4])
        seedobs = obs[obs.seed == s].set_index("method")
        _, B, t = capacity(s, r)
        for m, a in seedobs.iterrows():
            caps.append(
                dict(
                    seed=s,
                    method=m,
                    arm=a.arm,
                    obj=a.obj,
                    ceiling=min(B - t * a.arm),
                    at97=min(B - 0.97 * t),
                    slack=min(B - t * a.arm) - a.obj,
                )
            )
        gen = np.random.default_rng(s + 201000000)
        fs = paths(gen, 128)
        noise = gen.normal(size=(128, 96, 1, 32)) * 0.05
        phys = np.linalg.norm(
            fs[:, :, :, 2:4] - gs[0, None, :, None, 2:4], axis=-1
        ).mean(0)
        # True symmetric goal pair about x, separate from the inherited noisy mirror.
        even = 0.0
        odd = 0.0
        delta = goal[0] - x
        for fold in [0, 1]:
            U = data["full" + str(fold)][i]
            g = delta @ U
            z = fs @ (M.T @ U) + noise @ U - (x @ U)[None, :, None]
            plus = np.linalg.norm(z - g[None, :, None], axis=-1).mean(0)
            minus = np.linalg.norm(z + g[None, :, None], axis=-1).mean(0)
            even = even + (plus + minus) / 4
            odd = odd + (minus - plus) / 4
        target = even - odd
        # Recover five successive physical positions under the exact archived draws.
        rng = np.random.default_rng(s + 68000000)
        d = sample(s, "scarce", r, 67, 32)
        state = d["states"].reshape(-1, 8)
        gap = np.linalg.norm(state[:, :2] - state[:, 2:4], axis=1) - r
        for pick in (gap < 0, (gap >= 0) & (gap < 0.25), gap >= 0.25):
            pool = np.flatnonzero(pick)
            rng.choice(pool, 32, replace=len(pool) < 32)
        rng.uniform(-np.pi, np.pi, 96)
        rng.normal(size=x.shape)
        np.testing.assert_array_equal(rng.normal(size=u.shape), u)
        traj = [np.repeat(start[:, None], 32, 1)]
        for j in range(5):
            traj.append(
                advance(traj[-1], u[:, :, j], r, rng.normal(size=(96, 1, 8)), "scarce")
            )
        np.testing.assert_allclose(traj[-1], y)
        for m, w in weights.items():
            w = {k: v[i].astype(float) for k, v in w.items()}
            direct = m.endswith("D")
            v, raw, e, b = score(w, x, u, goal[0], direct)
            c = v.argmin(1)
            zero = score(w, x, u, goal[0], direct, True)[0].argmin(1)
            clean = (gs[0] - start) @ M.T
            clean_score = score(w, x, u, x + clean, direct)[0]
            U = data["full0"][i]
            gnorm = np.linalg.norm(delta @ U, axis=1)
            trainlike = x + 0.5 * (delta @ U / gnorm[:, None]) @ U.T
            proj_score = score(w, x, u, trainlike, direct)[0]

            def regret(arr):
                return (physical[idx, arr.argmin(1)] - physical.min(1)).mean()

            assert abs(regret(v) - seedobs.loc[m, "regret"]) < 1e-7

            def rms(a):
                return np.sqrt(np.mean(contrast(a) ** 2))

            def alignment(a, b):
                return np.mean(contrast(a) * contrast(b)) / max(1e-10, rms(a) * rms(b))

            rows.append(
                dict(
                    method=m,
                    seed=s,
                    proxy=regret(target),
                    physical=regret(phys),
                    clean=regret(clean_score),
                    projected_goal=regret(proj_score),
                    support=((gnorm >= 0.25) & (gnorm <= 0.75)).mean(),
                    offplane=np.linalg.norm(delta - (delta @ U) @ U.T, axis=1).mean(),
                    blank_agreement=(c == zero).mean(),
                    predicted=contrast(v)[idx, c].mean(),
                    actual=contrast(target)[idx, c].mean(),
                    physical_change=contrast(phys)[idx, c].mean(),
                    e_hat=contrast(e)[idx, c].mean(),
                    e_true=contrast(even)[idx, c].mean(),
                    b_hat=contrast(b)[idx, c].mean(),
                    b_true=contrast(odd)[idx, c].mean(),
                    std_e=rms(e),
                    std_b=rms(b),
                    std_even=rms(even),
                    std_odd=rms(odd),
                    alignment=alignment(v, target),
                    align_even=alignment(e, even),
                    align_odd=alignment(b, odd),
                    oracle_even=regret(even - b),
                    oracle_odd=regret(e - odd),
                    first_norm=np.linalg.norm(u[idx, c, 0], axis=1).mean(),
                    random_norm=np.linalg.norm(u[:, :, 0], axis=2).mean(),
                )
            )
            for j in range(32):
                rank = np.argsort(v, axis=1)[:, j]
                bins.append(
                    dict(
                        method=m,
                        seed=s,
                        order=j + 1,
                        predicted=contrast(v)[idx, rank].mean(),
                        expected=contrast(target)[idx, rank].mean(),
                        physical=contrast(phys)[idx, rank].mean(),
                    )
                )
            if m == "CS":
                for label, k in [
                    ("CS", c),
                    ("whole", raw.argmin(1)),
                    ("best", physical.argmin(1)),
                ]:
                    for h, z in enumerate(traj):
                        pos = z[idx, k]
                        pathrows.append(
                            pd.DataFrame(
                                dict(
                                    seed=s,
                                    goal=idx,
                                    method=label,
                                    t=h,
                                    ax=pos[:, 0],
                                    ay=pos[:, 1],
                                    ox=pos[:, 2],
                                    oy=pos[:, 3],
                                    gx=gs[0, :, 2],
                                    gy=gs[0, :, 3],
                                    action=k,
                                    distance=physical[idx, k],
                                    r=r,
                                )
                            )
                        )
    pd.DataFrame(rows).to_csv(E / "diagnostics.csv", index=False)
    pd.DataFrame(caps).to_csv(E / "capacity.csv", index=False)
    pd.DataFrame(bins).to_csv(E / "ranks.csv", index=False)
    pd.concat(pathrows).to_csv(E / "paths.csv.gz", index=False)
    print(pd.DataFrame(rows).groupby("method").mean().round(5).T.to_string())


if __name__ == "__main__":
    main()
