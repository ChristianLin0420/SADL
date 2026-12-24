import numpy as np
import torch
from experiments.pusht_extension.train import cap, reverse, Extension, Run
from experiments.pusht_extension.measure import ranking, decoder, route
from experiments.pusht_extension.stimuli import poses
from experiments.pusht.design import classify


def test_pulse(monkeypatch):
    r = Extension.__new__(Extension)
    r.total, r.half, r.mode = 5017, 2508, "early"
    ema = r.peira = object()
    monkeypatch.setattr(Run, "update", lambda self: self.peira)
    r.step = 2508
    assert r.update() is ema
    r.step = 2509
    assert r.update() is None and r.peira is ema
    r.step = 5016
    assert r.update() is None and r.peira is ema


def test_cap():
    x = torch.randn(32, 192, requires_grad=True)
    z = cap(None, None, x)
    assert z.shape == x.shape and torch.linalg.matrix_rank(z) == 4
    torch.testing.assert_close(z.square().mean(), x[:, :4].square().mean())
    z.sum().backward()
    assert torch.all(x.grad[:, :4] == 48) and not x.grad[:, 4:].any()


def test_reversed():
    curve = [
        dict(pct=i, agent=0.6 if i >= 45 else 0.8, block=0.85) for i in range(0, 51, 5)
    ]
    assert classify(curve) == "retained"
    assert classify(reverse(curve)) == "selective_loss"


def test_routes():
    for factor, idx in [("agent", 0), ("block", 2)]:
        paths = list(poses(factor))
        assert len(set(x.tobytes() for x in paths)) == 24
        for x in paths:
            assert len(np.unique(x, axis=0)) == 41
            assert np.flatnonzero(np.ptp(x, axis=0)).tolist() in ([idx], [idx + 1])
            sl = slice(idx, idx + 2)
            assert route(x, x, np.eye(7), 1.0, sl)["relative_error"] == 0
            flat = route(x * 0, x, np.eye(7), 1.0, sl)
            assert (
                flat["constant"] == 1
                and flat["relative_error"] == 1
                and flat["jag"] is None
            )


def test_ranking_and_contrast():
    np.testing.assert_equal(ranking(np.arange(3), np.ones(3)), [1, 0.5, 0])
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 4))
    y = 3 * x + 200
    w = decoder(x, y)
    np.testing.assert_allclose(np.diff(x, axis=0) @ w, np.diff(y, axis=0), atol=0.0001)
    pred, other, a, b = rng.normal(size=(4, 32, 3))

    def dist(u, v):
        return np.sum((u - v) ** 2, axis=1)

    expected = ranking(dist(pred, a) + dist(other, b), dist(pred, b) + dist(other, a))
    dot = ((pred - other) * (a - b)).sum(1)
    np.testing.assert_equal(expected, ranking(-dot, dot))
