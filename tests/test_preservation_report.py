import numpy as np
import pandas as pd
import pytest
from experiments.preservation.downstream import comparison
from experiments.preservation.feasibility import support, T
from experiments.preservation.report import draws


def test_weighted_support():
    np.testing.assert_allclose(
        support(np.eye(4)), np.where(T <= 1, 1 + 0.5 * T, 0.5 + T)
    )
    assert (support(np.eye(4)) - 0.93 * T).min() == pytest.approx(0.57)


def test_crossed_comparisons_reject_missing_arms_and_changed_bank():
    bank = []
    trials = []
    for seed in range(2):
        for goal, direction in enumerate(("lift", "lower")):
            for arm in ("A", "B"):
                bank.append(
                    dict(
                        seed=seed,
                        method=arm,
                        direction=direction,
                        task=goal,
                        best_cm=1.0,
                        predicted=1.0,
                        predicted_choice=1,
                    )
                )
                for mode in ("base", "matched"):
                    trials.append(
                        dict(
                            seed=seed,
                            method=arm,
                            mode=mode,
                            direction=direction,
                            goal=goal,
                            hit=int(arm == "A" and mode == "matched"),
                        )
                    )
    b, t = pd.DataFrame(bank), pd.DataFrame(trials)
    assert comparison(b, t, "A", "B")[-1]["delta"] == 100
    with pytest.raises(ValueError):
        comparison(b, t.iloc[1:], "A", "B")
    b.loc[0, "best_cm"] = 5
    with pytest.raises(ValueError):
        comparison(b, t, "A", "B")
    assert draws([0.0, 0.0])["hi"] == 0
