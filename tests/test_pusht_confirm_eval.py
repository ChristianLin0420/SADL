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


def test_undefined_correlation():
    from experiments.pusht_confirm.resume import comparable
    from experiments.pusht_confirm.scores import correlation
    import pytest

    assert comparable([dict(agent_rho=np.nan, block_rho=0.2)]) == comparable(
        [dict(agent_rho=float("nan"), block_rho=0.2)]
    )
    with pytest.raises(ValueError):
        comparable([dict(agent_rho=np.nan, block_rho=0.2, agent=np.nan)])
    assert correlation(np.ones(12), np.arange(12)) is None


def test_constant_site_keeps_primary(monkeypatch):
    from experiments.pusht_confirm import scores

    y = np.random.default_rng(8).normal(size=(16, 6))
    b = SimpleNamespace(probes={"train": (None, y, y), "test": (None, y, y)})
    grid = {
        k: (np.zeros((24 * 41, 2)), np.tile(np.arange(41)[None, :, None], (24, 1, 6)))
        for k in ["agent", "block"]
    }
    monkeypatch.setattr(
        scores.m,
        "features",
        lambda net, x: np.repeat(np.zeros((2, len(x), 1)), 192, axis=2),
    )
    monkeypatch.setattr(
        scores.m,
        "actions",
        lambda *a: dict(
            action={k: [0.0] for k in ["response", "latent_error", "latent_hold"]},
            fork={k: [0.0] for k in ["differential_sq", "null_sq", "image_effect"]},
        ),
    )
    monkeypatch.setattr(scores, "extra", lambda *a: {})
    result = scores.score(
        None, b, grid, None, {s + "_" + k: 0.001 for s in "ZH" for k in scores.GROUPS}
    )
    for s in "ZH":
        for k in ("agent", "block"):
            assert result["scores"][s + "_" + k + "_error"] == 1
            assert result["scores"][s + "_" + k + "_flat"] == 24
            assert result["scores"][s + "_" + k + "_spread"] is None


def test_paired_gpu_assignment(monkeypatch):
    from experiments.pusht_confirm.device import owner, verify
    import pytest

    assert [owner(i) for i in range(4200, 4210)] == [1] * 5 + [0] * 5
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    for d in (0, 1):
        with pytest.raises(RuntimeError):
            verify(d)
