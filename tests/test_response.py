import numpy as np
import torch
from experiments.response.theory import theory
from experiments.response.env import sample, twins
from experiments.response.eval import bank
from mh_peira_svreg.response import Response, overlap, reward


def test_symmetry():
    d = sample(9001, "scarce", 0.45, 99, 4)
    x, u, Y, g = twins(d, 9001, "scarce")
    d1 = (Y[1][:, 0] - Y[1][:, 1]) / 0.2
    np.testing.assert_allclose(d1[:, 0], 0.35, atol=1e-6)
    np.testing.assert_allclose(d1[:, 2], 0.35 * (g == 0), atol=1e-6)
    assert np.max(abs(d1[:, 4:])) == 0


def test_noise_and_degenerate():
    a = bank(9002, "none", 0)
    assert np.ptp(a[3], axis=1).max() == 0
    assert bank(9002, "none", 0)[5] == a[5]
    assert bank(9002, "scarce", 0.4)[5] != a[5]


def test_score_grad():
    rng = np.random.default_rng(17)
    x = torch.tensor(rng.normal(size=(2, 8, 3)), requires_grad=True)
    C = torch.eye(8, dtype=torch.double)[None].repeat(2, 1, 1)
    G = C.clone()
    G[:, 0, 0] = -1
    assert torch.autograd.gradcheck(lambda t: reward(t, C, G), (x,))
    assert torch.isfinite(reward(x * 0, C, G)).all()
    q = torch.linalg.qr(torch.tensor(rng.normal(size=(2, 3, 3)))).Q
    torch.testing.assert_close(reward(x @ q, C, G), reward(x, C, G))


def test_theory():
    d = theory()
    assert (d.query("case=='tilted' and eta>0").gradient > 1e-5).all()
    assert (d.query("case=='object' and eta==.15").min_eig < 0).all()


def test_no_label_dependency():
    d = sample(9001, "scarce", 0.42, 101, 5)
    for k in ("states", "contacts", "mixing"):
        del d[k]
    r = Response(d, 9001)
    A, B = r.block(d, [0, 1])[0]
    assert abs(overlap(A, A) - 1) < 1e-9
    np.testing.assert_allclose(r.matrix(A, B), r.matrix(B, A), atol=1e-8)
