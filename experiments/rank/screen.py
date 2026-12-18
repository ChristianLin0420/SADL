"""Privileged evaluation, independent conditional futures and fixed historical candidates."""

import numpy as np
import pandas as pd
import hashlib, json
from pathlib import Path
from experiments.use.replay import tasks, commands, distance
from experiments.use.targets import ROOT as OLD

E = OLD.parents[1] / "rank" / "evidence"


def digest(*xs):
    return hashlib.sha256(
        b"".join(np.ascontiguousarray(x).tobytes() for x in xs)
    ).hexdigest()


def screen(first=11000):
    cohort = f"scarce_{first}_" + ("grid" if first == 11000 else "cal")
    obs = dict(np.load(OLD / f"scarce_{first}.npz"))
    models = {
        m: dict(np.load(OLD / "models" / cohort / (m + ".npz")))
        for m in ("C10", "H10", "C11", "H11", "C00", "H1")
    }
    old = pd.read_csv(OLD / (cohort + "_goals.csv.gz"))
    rows = []
    hashes = []
    for i, r in enumerate(obs["radius"]):
        s = first + i
        x, state, gs, goal, u, y, M, paths = tasks(s, "scarce", r)
        hashes.append(
            dict(seed=s, bank=digest(state, x, goal, u), evaluation=digest(y))
        )
        truth = distance(y[:, :, 2:4], gs[0, :, 2:4])
        U = [M.T @ obs[f"full{j}"][i] for j in range(2)]
        g = [goal[0] @ obs[f"full{j}"][i] for j in range(2)]
        rng = np.random.default_rng(s + 201000000)
        full = paths(rng, 128)
        phys = np.linalg.norm(full[:, :, :, 2:4] - gs[0, None, :, None, 2:4], axis=-1)
        noise = rng.normal(size=(128, 96, 1, 32)) * 0.05
        target = (
            sum(
                np.linalg.norm(
                    full @ V + noise @ obs[f"full{j}"][i] - g[j][None, :, None], axis=-1
                )
                for j, V in enumerate(U)
            )
            / 2
        )
        costs = {
            "physical32": phys[:32].mean(0),
            "projected32": target[:32].mean(0),
            "physical": phys.mean(0),
            "projected": target.mean(0),
            "realized": truth,
        }
        for m, w in models.items():
            w = {k: a[i].astype(float) for k, a in w.items()}
            W = w["encoder"].T
            costs[m] = distance(commands(w, x, u), goal[0] @ W)
            np.testing.assert_array_equal(
                costs[m].argmin(1), old[old.seed == s][m + "_id"]
            )
            if m == "C10":
                costs["code"] = np.linalg.norm(
                    full @ (M.T @ W) + noise @ W - (goal[0] @ W)[None, :, None], axis=-1
                ).mean(0)
        for m, c in costs.items():
            ranked = np.argsort(c, axis=1, kind="stable")
            a = np.take_along_axis(truth, ranked, axis=1)
            best = truth.min(1)
            for group, sl in [
                ("balanced", slice(None)),
                ("contact", slice(32)),
                ("near", slice(32, 64)),
                ("far", slice(64, None)),
            ]:
                rows.append(
                    dict(
                        seed=s,
                        method=m,
                        stratum=group,
                        regret=(a[:, 0] - best)[sl].mean(),
                        **{
                            f"top{k}": (a[:, :k].min(1) <= 0.2)[sl].mean()
                            for k in [1, 4, 8, 16, 32]
                        },
                        rank=(
                            1
                            + (
                                (a < a[:, :1] - 1e-9).sum(1)
                                + 0.5 * ((abs(a - a[:, :1]) <= 1e-9).sum(1) - 1)
                            )
                        )[sl].mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(E / f"screen{first}.csv", index=False)
    pd.DataFrame(hashes).to_csv(E / f"hashes{first}.csv", index=False)
    a = df.query("stratum=='balanced'").groupby("method").mean(numeric_only=True)
    print(a.round(5).to_string(), flush=True)
    if first == 11000:
        gain = float(a.loc["C10", "regret"] - a.loc["projected", "regret"])
        (E / "screen.json").write_text(
            json.dumps(dict(gain=gain, passed=gain >= 0.020), indent=2)
        )


if __name__ == "__main__":
    screen()
    screen(11100)
