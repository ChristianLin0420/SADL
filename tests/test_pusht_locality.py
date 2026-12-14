import numpy as np
import pytest
import torch
from experiments.pusht_locality.design import indices, pairs, Within, coefficient
from mh_peira_svreg.mh_peira import second_moments


def test_marginals():
    idx = indices(256, 4100, 0)
    np.testing.assert_array_equal(idx, indices(256, 4100, 0))
    assert not np.array_equal(idx, indices(256, 4100, 1))
    assert (np.sort(idx, axis=1) == np.arange(1, 8)).all()
    assert set(abs(idx - np.arange(7)).flatten()) == {2, 3, 4, 5}
    z = torch.randn(256, 8, 5, dtype=torch.float64, requires_grad=True)
    p = pairs(z, idx)
    torch.testing.assert_close(p[:, 0], z[:, :7].reshape(-1, 5))
    torch.testing.assert_close(second_moments(z, 1)[1], second_moments(p, 1)[1])
    loss = Within(5, horizons=(1,), total_steps=2509)
    loss.idx = idx
    loss(z)["loss"].backward()
    assert torch.isfinite(z.grad).all() and (z.grad[:, [0, -1]].norm(dim=-1) > 0).all()


def test_exposure():
    for a, n in [("W", 2509), ("D", 3512)]:
        w = np.array([coefficient(a, t) for t in range(1, 5018)])
        assert w.sum() == pytest.approx(2509, abs=1e-10)
        assert (np.diff(w) <= 0).all() and np.count_nonzero(w) == n
        assert w[1505] == 1 and w[3512] == 0
    with pytest.raises(ValueError):
        coefficient("D", 0)
    np.testing.assert_allclose(w[1505:3513] + w[1505:3513][::-1], 1, atol=1e-15)
