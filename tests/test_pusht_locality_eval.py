import numpy as np
import pandas as pd
from experiments.pusht_locality.rules import decide, delta
from experiments.pusht_locality.supplement import (
    frame_pairs,
    distances,
    inverse,
    rbf,
    r2,
)


def fixture():
    return pd.DataFrame(
        [
            dict(
                seed=i,
                arm=a,
                Z_agent_error=0.2 if a in "ED" else 0.4,
                Z_block_error=0.1 if a == "D" else 0.2,
                success=0.4,
                fork_assignment=0.5 if a == "A" else 0.6,
                **{
                    s + "_" + k: 0.7
                    for s in "ZH"
                    for k in ("block", "agent", "orientation")
                },
            )
            for i in range(4100, 4110)
            for a in "AEWD"
        ]
    )


def test_locality_and_guard():
    t = fixture()
    assert decide(t)["locality"] and decide(t)["taper"]
    assert all(decide(t)["guards"]["E"].values())
    t.loc[t.arm == "W", "Z_agent_error"] = 0.21
    assert not decide(t)["locality"]
    t.loc[t.arm == "E", "Z_block_error"] = 0.256
    t.loc[(t.arm == "E") & (t.seed == 4100), "Z_block_error"] = 0.05
    assert delta(t, "EA", "Z_block_error").mean() > -0.05
    assert not decide(t)["guards"]["E"]["block"]
    t.loc[(t.arm == "E") & (t.seed == 4101), "Z_block"] = 0.2
    assert decide(t)["flags"][0]["seed"] == 4101


def test_costs_and_sequences():
    i, j = frame_pairs(16)
    assert len(i) == 20000 and (i // 8 != j // 8).all()
    states = np.zeros((16, 6))
    th = np.deg2rad([170] * 8 + [-170] * 8)
    states[:, 4] = np.sin(th)
    states[:, 5] = np.cos(th)
    states[8:, 0] = 15
    cost = distances(states)
    np.testing.assert_allclose(cost["full"], 25)
    z = np.arange(16)[:, None]
    p = inverse(z, True)
    assert p.shape == (14, 2) and (np.diff(p) == 1).all() and 7 not in p[:, 0]


def test_nonlinear_train_only():
    x = np.random.default_rng(52).normal(size=(640, 5))
    u, v = rbf(x, x[:64])
    np.testing.assert_allclose(u[:64], v, atol=1e-12)
    assert (r2(x, x, x, x, 0.001) > 0.9999).all()
