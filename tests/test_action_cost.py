import torch, numpy as np, pytest
from mh_peira_svreg.action_cost import labels, scores, initialize, forecast, cost_loss
from experiments.rank.evaluate import score
from experiments.rank.theory import check
from experiments.response.run import Model
from experiments.use.env import sample


def test_symmetry():
    torch.manual_seed(15)
    y, d = torch.randn(2, 8, 2), torch.randn(2, 8, 2)
    e, b = labels(y, d)
    t, o = labels(y, -d)
    assert torch.equal(e, t) and torch.equal(b, -o)
    torch.testing.assert_close(e - b, (y - d).norm(dim=-1) - d.norm(dim=-1))
    x, z = torch.randn_like(e), torch.randn_like(b)
    torch.testing.assert_close(
        (x - e) ** 2 + (z - b) ** 2,
        ((x - z - (e - b)) ** 2 + (x + z - (e + b)) ** 2) / 2,
    )


def make():
    ds = [{"train": sample(42, "scarce", 0.25, 0, 2)}]
    m = Model(ds, [42], 3, "biased").double()
    m.interaction()
    m.cost = torch.nn.Parameter(initialize(1, 3, 506, "cpu").double())
    return m


@pytest.mark.parametrize("structured", [True, False])
def test_parity(structured):
    m = make()
    g = torch.Generator().manual_seed(10)
    x, goal, act = [
        torch.randn(*shape, generator=g, dtype=torch.double)
        for shape in [(6, 32), (6, 32), (6, 32, 5, 2)]
    ]
    z = x @ m.encoder[0].T
    a = forecast(
        m, z[:, None].expand(-1, 32, -1).reshape(1, -1, 3), act.reshape(1, -1, 5, 2)
    )
    d = ((goal - x) @ m.encoder[0].T)[:, None].expand(-1, 32, -1).reshape(1, -1, 3)
    flag = torch.tensor(structured)
    e, b = scores(a, d, m.cost, flag)
    ep, bp = scores(a, -d, m.cost, flag)
    torch.testing.assert_close(ep, e)
    torch.testing.assert_close(bp, -b)
    w = {k: v.numpy()[0] for k, v in m.state_dict().items()}
    val = score(w, x.numpy(), act.numpy(), goal.numpy(), not structured)[0]
    np.testing.assert_allclose(val, (e - b).reshape(6, 32).detach().numpy(), atol=1e-10)


@pytest.mark.parametrize("stop", [True, False])
def test_routes(stop):
    m = make()
    x, a, U, d = [
        torch.randn(*shape, dtype=torch.double)
        for shape in [(1, 4, 17, 32), (1, 4, 16, 2), (1, 32, 2), (1, 48, 2)]
    ]
    loss = cost_loss(m, m.encode(x), x, a, U, d, torch.tensor(True), torch.tensor(stop))
    loss.sum().backward()
    assert (m.encoder.grad.norm().item() == 0) == stop
    assert m.first.grad.norm() > 0 and m.cost.grad.norm() > 0


def test_profile():
    d = check()
    assert d.gradient.max() < 1e-9 and (d.profile - d.finite).abs().max() < 1e-7


def test_gap_bound():
    rng = np.random.default_rng(1234)
    c = rng.random((100, 32))
    x, y, z = rng.uniform(-0.02, 0.02, (3, 100, 32))
    p = c + x - y + z
    assert (c[np.arange(len(c)), p.argmin(1)] - c.min(1)).max() <= 2 * 0.06
