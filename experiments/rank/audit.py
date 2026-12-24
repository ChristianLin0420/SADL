"""Exact decomposition on a common bank, plus subgroups. Saved choices only."""

from .screen import E
from .report import bands
import pandas as pd
import numpy as np


def main():
    d = pd.read_csv(E / "scarce_11200_dev.csv")
    a = d.query("method=='CS'").set_index("seed")
    b = d.query("method=='C10'").set_index("seed")
    z = pd.read_csv(E / "diagnostics.csv").query("method=='CS'").set_index("seed")
    out = {
        "paired": a.paired - b.paired,
        "cost": a.cost - b.cost,
        "credit": a.credit - b.credit,
        "raw_minus_C10": a.raw - b.regret,
        "CS_minus_raw": a.regret - a.raw,
        "CS_minus_C10": a.regret - b.regret,
        "CS_minus_blank": a.regret - a.blank,
        "natural_minus_C10": a.natural - b.natural,
        "movement_minus_C10": a.movement - b.movement,
        "contact_minus_C10": a.contact_regret - b.contact_regret,
    }
    for k in [
        "predicted",
        "actual",
        "physical_change",
        "e_hat",
        "e_true",
        "b_hat",
        "b_true",
        "oracle_odd",
        "oracle_even",
        "blank_agreement",
        "proxy",
        "physical",
        "clean",
        "projected_goal",
    ]:
        out[k] = z[k]
    assert np.allclose(out["paired"], out["cost"] - out["credit"])
    assert np.allclose(out["CS_minus_C10"], out["raw_minus_C10"] + out["CS_minus_raw"])
    df = bands(out)
    df.to_csv(E / "mechanism.csv", index=False)
    print(df.round(5).to_string(index=False))
    p = pd.read_csv(E / "paths.csv.gz").query("t==5")
    r = p.pivot(index=["seed", "goal"], columns="method", values="distance")
    vals = []
    for label, v in [("all", r), ("contact", r[r.index.get_level_values("goal") < 32])]:
        vals.append(
            dict(
                subset=label,
                n=len(v),
                gain=((v.CS <= 0.2) & (v.whole > 0.2)).sum(),
                loss=((v.CS > 0.2) & (v.whole <= 0.2)).sum(),
                both=((v.CS <= 0.2) & (v.whole <= 0.2)).sum(),
                feasible=(v.best <= 0.2).sum(),
                regret=(v.CS - v.best).mean(),
                whole=(v.whole - v.best).mean(),
            )
        )
    print(vals)
    pd.DataFrame(vals).to_csv(E / "discordant.csv", index=False)


if __name__ == "__main__":
    main()
