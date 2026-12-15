import pandas as pd
import numpy as np
from types import SimpleNamespace
from experiments.pusht_confirm.rules import decide
from experiments.pusht_confirm.evaluate import starts


def test_decision_independence():
    rows = [
        dict(
            seed=i,
            arm=a,
            Z_agent_error=0.5 if a in "EM" else 0.8,
            Z_block_error=0.3,
            success=0.1,
            fork_assignment=0.7 if a == "E" else 0.6,
            **{
                s + "_" + k: 0.9
                for s in "HZ"
                for k in ("agent", "block", "orientation")
            },
        )
        for i in range(4200, 4210)
        for a in "AEML"
    ]
    t = pd.DataFrame(rows)
    b = pd.DataFrame(dict(smd=np.zeros(30), minimum=np.full(30, 300)))
    assert decide(t, b)["transfer"] and decide(t, b)["locality"]
    b.loc[0, "smd"] = 0.12
    assert decide(t, b)["transfer"] and not decide(t, b)["locality"]
    b.loc[0, "smd"] = 0.0
    t.loc[t.arm == "E", "Z_block_error"] = 0.356
    t.loc[(t.arm == "E") & (t.seed == 4200), "Z_block_error"] = 0.1
    assert not decide(t, b)["transfer"] and decide(t, b)["locality"]


def test_fresh_clip_starts():
    b = SimpleNamespace(
        probes={"test": (np.arange(148), None, None)},
        offset=np.arange(149) * 50,
        lengths=np.full(148, 50),
    )
    np.testing.assert_array_equal(starts(b), np.arange(148) * 50 + 5)
