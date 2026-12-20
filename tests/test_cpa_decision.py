"""Visible endpoints, joint success geometry, and calibration guard."""

import numpy as np
from experiments.cpa_decision.tasks import C, distances, proposals, visible
from experiments.cpa_decision.fit import features, protect


def test_stability_when_identical():
    s = np.array([100, 100, 125, 125, 0.0])
    donor = np.zeros((32, 25, 2))
    bank = proposals(s, s, donor, np.random.default_rng(1))
    assert bank.shape == (32, 25, 2)
    assert (bank[0] == 0).all() and np.max(abs(bank)) <= 1
    np.testing.assert_allclose(bank[1:].sum(1), 0, atol=1e-5)


def test_wrapped_angle_and_joint_radius():
    d = distances(
        np.array([12, 0, 0, 16, 2 * np.pi - 0.1]), np.array([0, 0, 0, 0, 0.1])
    )
    np.testing.assert_allclose(d, [20, 0.2, 12, 16])
    assert not (d[0] < 20 and d[1] < np.pi / 9)


def test_visible_pusher():
    frame = np.ones((224, 224, 3), dtype=np.uint8) * 255
    frame[10:20, 30:40] = [65, 105, 225]
    frame[70:80, 120:150] = [119, 136, 153]
    np.testing.assert_allclose(
        visible(frame)[:4], np.array([35, 15, 135, 75]) * 512 / 224
    )


def test_action_permutation():
    rng = np.random.default_rng(1)
    u = rng.normal(size=(6, 32, 25, 2))
    z = rng.normal(size=(6, 4, 192))
    x = rng.normal(size=(6, 10, 2))
    order = rng.permutation(32)
    for v in [z, None]:
        np.testing.assert_allclose(
            features(u[:, order], x, v), features(u, x, v)[:, order]
        )


def test_preservation():
    q = np.zeros((C, 32))
    q[:, 1] = 0.95
    ref = np.zeros(C, int)
    hit = np.zeros_like(q, dtype=bool)
    assert protect(q, ref, hit)["threshold"] == 2
    hit[:11, 1] = True
    assert protect(q, ref, hit)["threshold"] == 2
    hit[:12, 1] = True
    assert protect(q, ref, hit)["threshold"] == 0
    hit[:, 0] = True
    assert protect(q, ref, hit)["threshold"] == 2
