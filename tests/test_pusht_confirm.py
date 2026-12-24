import numpy as np
import pytest
import torch
from experiments.pusht_confirm.design import select, Matched, magnitudes


def test_matching():
    x = np.random.default_rng(80).normal(size=(256, 8, 5))
    x[:, :, 4] *= 0.1
    ix, ms = select(x, 4200, 12)
    assert len(ix[0]) == len(ix[1]) > 0
    for a, b in zip(ix, select(x, 4200, 12)[0]):
        assert len(np.unique(a)) == len(a)
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ms[0][ix[0]] // 2, ms[1][ix[1]] // 2)


def test_impossible():
    x = np.zeros((2, 8, 5))
    x[:, :, 0] = 10 * np.arange(8)
    with pytest.raises(ValueError, match="empty"):
        select(x, 4200, 1)


def test_periodic_angle():
    x = np.zeros((1, 8, 5))
    x[:, 1, 4] = np.deg2rad(359.0)
    assert magnitudes(x, 1)[0, 2] == pytest.approx(1.0)


@pytest.mark.parametrize("lag", [1, 2])
def test_matched_gradients(lag):
    z = torch.randn(4, 8, 5, requires_grad=True)
    loss = Matched(5, horizons=(1,))
    loss.chosen = np.arange(24)
    loss.lag = lag
    q = loss(z)
    q["loss"].backward()
    assert q["pairs_h1"] == 24 and torch.isfinite(z.grad).all()
    assert (z.grad[:, [0, 5 + lag]].norm(dim=-1) > 0).all()
    if lag == 1:
        assert not z.grad[:, 7].any()


def test_count_not_rounded_by_autocast_dtype():
    loss = Matched(5, horizons=(1,))
    loss.chosen = np.arange(379)
    loss.lag = 2
    assert loss(torch.randn(80, 8, 5, dtype=torch.bfloat16))["pairs_h1"] == 379
