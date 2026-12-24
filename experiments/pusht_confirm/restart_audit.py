"""Validation-only comparison of the superseded and locked launches."""

import pandas as pd
from .design import OUT, DEST, read, digest
from experiments.pusht_replication.analysis import events


def main():
    rows = []
    for d in sorted((OUT / "before_pair_lock").glob("42*")):
        assert not any((d / p).exists() for p in ("metrics.json", "planning.json"))
        previous = read(d / "curve.json")
        final = read(OUT / d.name / "curve.json")
        assert [x["pct"] for x in previous] == [
            x["pct"] for x in final[: len(previous)]
        ]
        row = dict(
            key=d.name,
            old_curve=digest(d / "curve.json"),
            complete=(d / "complete.json").exists(),
            pct=previous[-1]["pct"],
        )
        for k, trace in [("previous", previous), ("paired", final[: len(previous)])]:
            for target in ("agent", "block"):
                row[k + "_" + target] = trace[-1][target]
                row[k + "_" + target + "_loss"] = (
                    events(trace, target)["lost"] if row["complete"] else None
                )
            row[k + "_rank"] = trace[-1]["rank"]
        rows.append(row)
    df = pd.DataFrame(rows)
    assert len(df) == 9 and df.complete.sum() == 7
    DEST.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEST / "restart_audit.csv", index=False)
    print(df.drop(columns="old_curve").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
