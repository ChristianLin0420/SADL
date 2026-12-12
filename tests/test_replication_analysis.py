import numpy as np
from experiments.pusht_replication.evaluate import fit, select
from experiments.pusht_replication.analysis import summarize, events, episode_interval


def test_validation_selection():
    assert select(
        {
            "a": {"p": [0, 1, 0], "b": [0.9, 0.5, 2]},
            "b": {"p": [0, 1, 0], "b": [0.2, 0.5, 1]},
        }
    ) == dict(p=100.0, b=1.0)
    rng = np.random.default_rng(12)
    x = rng.normal(size=(256, 6))
    y = x * 2 + 5
    w = fit(x, y, 0.001)
    np.testing.assert_allclose((x - x.mean(0)) @ w + y.mean(0), y, atol=0.0001)


def test_two_checkpoints():
    trace = [
        dict(pct=i, agent=0.91, block=0.3 if i in (5, 45, 50, 60) else 0.8)
        for i in range(0, 101, 5)
    ]
    e = events(trace, "block")
    assert (e["acquired"], e["lost"], e["recovered"], e["mid"]) == (
        15,
        50,
        70,
        "selective_loss",
    )
    assert events(trace, "agent")["lost"] is None


def test_pairing():
    d = np.arange(10)
    r = summarize(d)
    assert (
        r["mean"] == 4.5
        and r["positive"] == 9
        and r["loo_min"] == 4
        and r["loo_max"] == 5
    )
    r = episode_interval(np.repeat(d[:, None], 50, axis=1))
    assert r["lower"] == r["upper"] == 4.5
