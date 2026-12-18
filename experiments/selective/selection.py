"""Only tuning episodes enter the policy choice."""

import json
import pandas as pd
import numpy as np
from pathlib import Path

E = Path("docs/mh_peira/conditional/selective/evidence")


def choose(d):
    t = d[
        (d.split == "tune")
        & d.model.isin(["H10", "C10"])
        & ~d.policy.isin(["whole", "single", "ensemble"])
    ]
    t = t.groupby(["policy", "seed"]).difference.mean().unstack()
    assert t.shape == (6, 16) and not t.isna().any().any()
    z = pd.DataFrame(dict(delta=t.mean(1), se=t.sem(1)))
    z["upper"] = z.delta + z.se
    z["order"] = z.index.astype(float)
    return z.sort_values(["upper", "order"], ascending=[True, False])


if __name__ == "__main__":
    z = choose(pd.read_csv(E / "logged.csv"))
    print(z)
    z.to_csv(E / "tuning.csv")
    (E / "threshold.json").write_text(
        json.dumps(
            dict(threshold=z.index[0], source="tune", seeds=list(range(11200, 11216))),
            indent=2,
        )
        + "\n"
    )
