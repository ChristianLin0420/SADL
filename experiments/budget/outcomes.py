"""Post hoc decomposition of hit gains vs mean regret on shared task IDs."""

from pathlib import Path
import pandas as pd
import numpy as np

E = Path("docs/mh_peira/conditional/budget/evidence")


def run():
    old, new = [pd.read_csv(E / d / "choices.csv.gz") for d in ("old", "new")]
    old = old[old.method.isin(["whole", "signed", "joint", "direct", "short"])]
    new = new[new.method.isin(["paired", "residual", "separate", "movement"])]
    df = pd.concat([old, new])
    records = []
    for (model, panel, seed), d in df.groupby(["model", "panel", "seed"]):
        f = d[d.method == "paired"].set_index("task")
        for k, t in d.groupby("method"):
            t = t.set_index("task").loc[f.index]
            assert np.allclose(f.distance - f.regret, t.distance - t.regret)
            assert (f.reference == t.reference).all()
            gain = t.distance - f.distance
            for label, m in {
                "all": np.ones(len(f), bool),
                "won": f.success & ~t.success,
                "lost": ~f.success & t.success,
                "both": f.success & t.success,
                "neither": ~f.success & ~t.success,
                "unreachable": ~f.available,
                "reachable": f.available,
            }.items():
                records.append(
                    dict(
                        seed=seed,
                        panel=panel,
                        model=model,
                        control=k,
                        group=label,
                        count=m.sum(),
                        changes=(f.action[m] != t.action[m]).sum(),
                        gain=gain[m].sum() / len(f),
                        extra_motion=(f.arm[m] - t.arm[m]).sum() / len(f),
                    )
                )
    r = pd.DataFrame(records)
    r.to_csv(E / "outcomes.csv", index=False)
    print(
        r.query(
            'panel=="balanced" and model=="C10" and control in ("signed","whole","residual")'
        )
        .groupby(["control", "group"])
        .agg(dict(count="sum", changes="sum", gain="mean", extra_motion="mean"))
        .round(5)
    )


if __name__ == "__main__":
    run()
