"""Offline interface check using historical trials only. Never trains or selects models."""

import numpy as np
import pandas as pd
from experiments.conditional.analyze import crossed
from .report import E, save


def comparison(bank, trials, treatment, reference):
    if treatment == reference:
        raise ValueError("distinct arms required")
    rows = []

    def matrices(frame, idx, key):
        wide = frame.pivot(index="seed", columns=["method", idx], values=key)
        a, b = wide[treatment], wide[reference]
        if (
            a.isna().any().any()
            or b.isna().any().any()
            or not a.columns.equals(b.columns)
        ):
            raise ValueError("incomplete pairing")
        return a.to_numpy(), b.to_numpy()

    def record(group, metric, a, b):
        rows.append(
            dict(
                treatment=treatment,
                reference=reference,
                group=group,
                metric=metric,
                **crossed(a - b)
            )
        )

    for direction in ("lift", "lower"):
        g = bank[bank.direction == direction]
        best, check = matrices(g, "task", "best_cm")
        if not np.allclose(best, check) or not np.allclose(best, best[0]):
            raise ValueError("different candidate banks")
        a, b = matrices(g, "task", "predicted_choice")
        u, v = matrices(g, "task", "predicted")
        changed = a != b
        if not np.allclose((u - v)[~changed], 0):
            raise ValueError("same choice with different regret")
        rows.append(
            dict(
                group="bank_" + direction,
                treatment=treatment,
                reference=reference,
                metric="disagreement",
                choices=changed.size,
                changed=int(changed.sum()),
                conditional_wins=int((u < v)[changed].sum()),
                covered=int((best[0] <= 4).sum()),
                goals=len(best[0]),
            )
        )
        record("bank_" + direction, "mean regret cm", u, v)
    base = None
    for mode in ["base", "matched"]:
        deltas = []
        for direction in ["lift", "lower"]:
            g = trials[(trials.direction == direction) & (trials["mode"] == mode)]
            if not g.hit.isin([0, 1]).all():
                raise ValueError("invalid success flags")
            u, v = matrices(g, "goal", "hit")
            record(mode, direction, 100 * u, 100 * v)
            deltas.append(100 * (u - v))
        rows.append(
            dict(
                group=mode,
                treatment=treatment,
                reference=reference,
                metric="balanced",
                **crossed(*deltas)
            )
        )
        if base is None:
            base = deltas
        else:
            rows.append(
                dict(
                    group="routing interaction",
                    treatment=treatment,
                    reference=reference,
                    metric="balanced",
                    **crossed(*(a - b for a, b in zip(deltas, base)))
                )
            )
    return rows


if __name__ == "__main__":
    root = E.parents[1] / "evidence"
    rk = pd.read_csv(root / "ranking.csv")
    tr = pd.read_csv(root / "trials.csv")
    # Original archived controllers used the earlier, unprotected CPA.
    for key in ["method", "mode", "seed", "goal"]:
        assert tr[key].notna().all()
    assert len(rk) == 432 and len(tr) == 1152 and tr.work.sum() == 12931840
    assert tr.groupby(["seed", "method", "direction"])["goal"].nunique().eq(16).all()
    pairs = [
        r
        for ref in ["H1", "HistoryShuffle", "PairShuffle", "SV"]
        for r in comparison(rk, tr, "CPA", ref)
    ]
    report = pd.DataFrame(pairs)
    old = pd.read_csv(root / "control_effects.csv")
    for r in report.query("group in ['base','matched']").itertuples():
        ref = old.query(
            "control==@r.reference and mode==@r.group and metric==@r.metric"
        ).iloc[0]
        np.testing.assert_allclose(
            [r.delta, r.lo, r.hi],
            ref[["delta", "lo", "hi"]].to_numpy(dtype=float),
            atol=1e-6,
        )
    save(report, "historical_dry_run")
    print("Verified archived controller contrasts. No constrained model evaluated.")
