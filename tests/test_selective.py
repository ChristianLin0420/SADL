import torch, numpy as np, pytest
from mh_peira_svreg.selective import moment, direct, auxiliary, history_product, legs
from mh_peira_svreg.override import features, policies, value
from experiments.selective.theory import check
from experiments.selective.selection import choose
from experiments.rank.evaluate import score


def rand(*shape):
    return torch.randn(*shape, dtype=torch.double)


def test_projection_and_error():
    torch.manual_seed(13)
    A = rand(7, 7)
    M = A + A.T
    S = torch.eye(7, dtype=torch.double)
    U = torch.linalg.qr(rand(7, 2)).Q
    V = torch.linalg.qr(U + 0.01 * rand(7, 2)).Q
    Q = S - U @ U.T
    G = moment(S, M, U)
    torch.testing.assert_close(U.T @ G @ U, U.T @ S @ U)
    torch.testing.assert_close(Q @ G @ Q, Q @ (S - M) @ Q)
    torch.testing.assert_close(U.T @ G @ Q, U.T @ S @ Q)
    norm = lambda a: torch.linalg.matrix_norm(a, 2)
    assert norm(G - moment(S, M, V)) <= 2 * norm(U @ U.T - V @ V.T) * norm(M)
    assert torch.equal(moment(S, M, None), S - M)


def test_energy_and_auxiliary():
    W = rand(2, 5).requires_grad_()
    A = rand(5, 5)
    S = A + A.T
    N = A @ A.T
    assert torch.autograd.gradcheck(lambda w: direct(w, S, N), (W,))
    assert torch.autograd.gradgradcheck(lambda w: direct(w, S, N), (W,))
    g = torch.autograd.grad(direct(W, S, N), W)[0]
    j = torch.autograd.grad(auxiliary(W, S, N, S, N), W)[0]
    torch.testing.assert_close(g, j)


def test_history():
    x = rand(9, 17, 5)
    a = rand(9, 16, 2)
    H, X, Y = legs(x, a, 10)
    assert torch.equal(H[0], a[0, :10].flatten()) and torch.equal(
        H[6], a[1, :10].flatten()
    )
    assert torch.equal(X[0], x[0, 10]) and torch.equal(Y[0], x[0, 11])
    with pytest.raises(ValueError):
        legs(x, a, 16)
    l = (rand(20, 5), rand(20, 5))
    r = (rand(20, 5), rand(20, 5))
    v = history_product(H.T @ H, l, r)
    torch.testing.assert_close(v, history_product(H.T @ H, r, l))
    torch.testing.assert_close(v, v.T)


def test_finite_and_stationary():
    c = check().query("actuator==.20").set_index("model")
    assert c.K.CPA > 0 > c.K.selective
    assert c.fixed.selective > 0 and c.inward.selective > 0
    assert c.gradient.max() < 1e-10 and (c.finite - c.K).abs().max() < 1e-7


def test_policy_value_exact():
    K = 32
    mu = rand(K).expand(K, -1)
    outcomes = rand(K)
    j = torch.arange(K)
    for k in (0, 8, 29):
        val = value(mu, j, outcomes, torch.full_like(j, k))
        torch.testing.assert_close(val.mean(), outcomes[k])


def test_ties_and_abstention():
    raw = torch.tensor([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]])
    pred = torch.tensor([[[0.0] * 4, [1.0] * 4, [2.0] * 4], [[0.0] * 4] * 3])
    p, _ = policies(raw, pred, torch.ones(2, 3), torch.ones(16), [0.0, float("inf")])
    assert p["0.0"].tolist() == [0, 2]
    assert torch.equal(p["inf"], p["whole"])


def test_order_invariance_and_rollout():
    w = dict(
        encoder=rand(3, 32),
        first=rand(12, 5),
        second=rand(3, 12),
        b1=rand(12),
        b2=rand(3),
        cross=rand(9, 6),
    )
    x = rand(6, 32)
    g = rand(6, 32)
    u = rand(6, 32, 5, 2)
    raw, p = features(w, x, g, u)
    perm = torch.randperm(32)
    a, b = features(w, x, g, u[:, perm])
    torch.testing.assert_close(raw[:, perm], a)
    torch.testing.assert_close(p[:, perm], b)
    ref = score({k: v.numpy() for k, v in w.items()}, x.numpy(), u.numpy(), g.numpy())[
        0
    ]
    np.testing.assert_allclose(raw.numpy(), ref, atol=1e-7)


def test_threshold_blind():
    import pandas as pd

    d = pd.DataFrame(
        [
            dict(
                seed=s,
                split=t,
                policy=str(l),
                model=m,
                difference=-l if t == "tune" else l,
            )
            for m in ["C10", "H10"]
            for s in range(16)
            for t in ("tune", "audit")
            for l in range(6)
        ]
    )
    assert choose(d).index[0] == "5"
    d.loc[d.split == "audit", "difference"] = -1e9
    assert choose(d).index[0] == "5"
