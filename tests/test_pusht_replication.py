import numpy as np
import torch
import pytest
from experiments.pusht_replication.design import permutation, views, Shuffled, ROOT, OUT
from mh_peira_svreg.mh_peira import second_moments, direct_mh_peira_energy


@pytest.mark.parametrize("n", [120, 256, 8])
def test_shuffle(n):
    ids = np.arange(n) // 2
    p = permutation(ids, 4101, 3)
    assert np.all(ids[p] != ids[:, None])
    np.testing.assert_equal(p, permutation(ids, 4101, 3))
    assert not np.array_equal(p, permutation(ids, 4101, 4))
    for col in p.T:
        np.testing.assert_equal(np.sort(col), np.arange(n))
    z = torch.randn(n, 8, 5, dtype=torch.float64, requires_grad=True)
    s, a = second_moments(z, 1)
    b = views(z, p)
    cross, c = second_moments(b, 1)
    torch.testing.assert_close(a, c)
    assert not torch.allclose(s, cross)
    loss = Shuffled(5, horizons=(1,)).double()
    loss.perm = p
    g = torch.autograd.grad(loss(z)["loss"], z)[0]
    h = torch.autograd.grad(direct_mh_peira_energy(views(z, p), horizons=(1,)), z)[0]
    torch.testing.assert_close(g, h)
    assert torch.isfinite(g).all() and g[:, 0].norm() > 0 and g[:, -1].norm() > 0


def test_invalid():
    with pytest.raises(ValueError):
        permutation([0, 0, 1], 3, 5)
    assert OUT != ROOT
