"""Deployable rankings, diagnostic distances and matched-goal reversal."""

import json
import sys
import pandas as pd
import numpy as np
from .targets import ROOT
from .replay import tasks, commands, distance
from .env import sample
from experiments.response.eval import response, decoder
from experiments.allocation.audit import moments, score


def read(p):
    return json.loads(p.read_text())


def evaluate(folder):
    r = read(folder / "receipt.json")
    case = r["case"]
    first = r["args"]["first"]
    phase = r["phase"]
    methods = [v[0] for g in r["groups"] for v in g]
    weights = {m: dict(np.load(folder / (m + ".npz"))) for m in methods}
    info = {m: read(folder / (m + ".json")) for m in methods}
    ft = dict(np.load(ROOT / f"{case}_{first}.npz"))
    rows = []
    goals = []
    for i, s in enumerate(r["seeds"]):
        radius = ft["radius"][i]
        x, start, gs, goal, u, y, M, _ = tasks(s, case, radius)
        dist = np.stack([distance(y[:, :, 2:4], g[:, 2:4]) for g in gs])
        best = dist.min(2)
        ties = np.ptp(dist[0], axis=1) < 1e-8
        idx = np.arange(96)
        goalrow = dict(
            seed=s,
            goal=idx,
            best=best[0],
            opposite_best=best[1],
            random=dist[0].mean(1),
            tie=ties,
        )
        fit = sample(s, case, radius, 89 if phase == "recovery" else 2, 12)
        test = sample(
            s, case, radius, 88 if phase == "recovery" else 3 if s >= 11400 else 1, 12
        )
        if case == "scarce" and phase not in ("freeze", "time"):
            nested = sample(s, case, radius, 69, 256)
            fitm = [moments(nested, size) for size in (12, 64, 256)]
            evalm = moments(sample(s, case, radius, 70, 256), 256)
        for m in methods:
            w = {key: v[i].astype(float) for key, v in weights[m].items()}
            assert all(np.isfinite(v).all() for v in w.values())
            W = w["encoder"].T
            z = commands(w, x, u)
            B, _ = decoder(fit, W)
            truth = info[m]["metrics"][i]
            assert info[m]["initial"] == r["initial"]
            C = ft["mean"][i]
            D = np.linalg.solve(
                W.T @ C @ W + 0.001 * np.eye(W.shape[1]),
                W.T @ C @ np.c_[ft["full0"][i], ft["full1"][i]],
            )
            choices = np.stack([distance(z, g @ W).argmin(1) for g in goal])
            c = choices[0]
            reg = dist[0, idx, c] - best[0]
            value = np.mean(
                [
                    dist[j, idx, choices[1 - j]] - dist[j, idx, choices[j]]
                    for j in (0, 1)
                ],
                0,
            )
            alt = distance(z @ D, goal[0] @ W @ D).argmin(1)
            for suffix, arr in [
                ("id", c),
                ("opp", choices[1]),
                ("value", value),
                ("regret", reg),
                ("target", alt),
            ]:
                goalrow[m + "_" + suffix] = arr
            row = dict(
                seed=s,
                method=m,
                phase=phase,
                case=case,
                active=r["active"][i],
                **truth,
                **response(w, W, B, test, case),
                regret=reg.mean(),
                contact_regret=reg[:32].mean(),
                near=reg[32:64].mean(),
                far=reg[64:].mean(),
                target_regret=(dist[0, idx, alt] - best[0]).mean(),
                success=(dist[0, idx, c] <= 0.2).mean(),
                coverage=(best[0] <= 0.2).mean(),
                ties=ties.mean(),
                armcost=np.linalg.norm(y[idx, c, :2] - start[:, :2], axis=1).mean(),
                value=value.mean(),
                change=(choices[0] != choices[1]).mean(),
                fail=int(truth["held"] > 0.03 or truth["reject"] >= 0.05),
                stall=int(truth["reject"] >= 0.05),
                before=r["prefix"][-1][1][i][1],
                batch_seconds=info[m]["seconds"],
                level=info[m]["level"],
                use=info[m]["use"],
                rankk=W.shape[1],
            )
            if case == "scarce" and phase not in ("freeze", "time"):
                for size, ff in zip((12, 64, 256), fitm):
                    row["obj" + str(size)] = score(W, ff, evalm)[1]
            rows.append(row)
        goals.append(pd.DataFrame(goalrow))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / (folder.name + "_results.csv"), index=False)
    pd.concat(goals).to_csv(ROOT / (folder.name + "_goals.csv.gz"), index=False)
    print(
        folder.name,
        df.groupby("method")[["arm", "obj", "regret", "value", "fail"]]
        .mean()
        .round(5)
        .to_string(),
        flush=True,
    )
    return df


def decide(df):
    a = df.groupby("method").mean(numeric_only=True)
    h = a.loc["H1"]
    rows = []
    for m in ("C11", "C12", "C21", "C22") if "C22" in a.index else ("C11",):
        c = a.loc[m]
        comparator = a.loc["H" + m[1:]]
        flags = dict(
            object_size=c.obj >= h.obj + 0.10,
            head_gain=c.obj > max(comparator.obj, a.loc["C00"].obj),
            preserve=c.arm >= h.arm - 0.05 and c.geometry >= h.geometry - 0.05,
            joint=c.joint >= h.joint,
            reliable=c.fail == 0,
            response=c.hit < h.hit and c.free < h.free + 0.02,
            goal=c.value > 0,
            regret_size=c.regret <= h.regret - 0.020,
            matched=c.regret < min(comparator.regret, a.loc["C00"].regret),
        )
        rows.append(
            dict(
                method=m,
                level=c.level,
                use=c.use,
                regret=c.regret,
                obj=c.obj,
                eligible=all(flags.values()),
                **flags,
            )
        )
    return pd.DataFrame(rows).sort_values(
        ["eligible", "regret", "obj", "level", "use"],
        ascending=[False, True, False, True, True],
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        df = evaluate(ROOT / "models" / name)
        if name.endswith(("_grid", "_cal")):
            result = decide(df)
            result.to_csv(ROOT / (name + "_decision.csv"), index=False)
            print(result.to_string(), flush=True)
