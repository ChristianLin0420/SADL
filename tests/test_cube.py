import numpy as np
import torch
from experiments.cube.data import PCTS
from experiments.cube.rules import classify, decision, integral, paired, scores, ridge
from experiments.cube.train import active
from experiments.cube.model import slowness


def test_exposure():
    for arm, count in zip("AELS", [0, 2531, 2531, 0]):
        assert sum(active(arm, i, 2531) for i in range(5062)) == count
    assert active("E", 2530, 2531) and not active("L", 2530, 2531)
    assert not active("E", 2531, 2531) and active("L", 2531, 2531)


def test_slow():
    z = torch.randn(4, 8, 192, requires_grad=True)
    loss = slowness(z)
    torch.testing.assert_close(loss, slowness(z * 4))
    loss.backward()
    assert z.grad[..., :-24].abs().sum() == 0 and z.grad[..., -24:].abs().sum() > 0
    assert slowness(z[:, 0:1].expand_as(z)) == 0


def test_events():
    g = np.ones(len(PCTS))
    h = g.copy()
    h[5:14] = 0.1
    s = classify(h, g)
    assert s["mid"] == "lost" and s["lost"] == PCTS[6] and s["recovered"] == PCTS[15]
    assert s["post_sustained"] and s["retained"]
    assert classify(h, h)["mid"] == "broad"
    assert classify(g, g)["mid"] == "retained"
    h[:14] = 0
    assert classify(h, g)["mid"] == "missed" and classify(h, g)["lost"] is None
    h[-1] = 0.4
    assert not classify(h, g)["post_sustained"]


def test_spacing():
    assert integral(np.array(PCTS)) == 25
    assert integral([1] * len(PCTS)) == 1


def test_signed_rules():
    d = {
        k: np.full(12, 0.06)
        for k in ["early", "arm", "free", "cube_error", "incremental", "contact"]
    }
    assert decision(d)["acquisition"] and not decision(d)["motion"]
    d["early"][:5] = -0.01
    assert not decision(d)["acquisition"]
    assert paired(d["early"])["positive"] == 7


def test_ridge():
    x = np.random.default_rng(1).normal(size=(1000, 12))
    y = x[:, :6]
    pred, w = ridge(x, y, x)
    np.testing.assert_allclose(pred - pred[0], (x - x[0]) @ w, atol=1e-10)
    assert scores(y, pred).min() > 0.99
    assert scores(y, np.zeros_like(y)).max() < 0.001
