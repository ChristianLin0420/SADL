import numpy as np
import torch
from itertools import product
from mh_peira_svreg.shared_target import Targets, decoder, level, use_loss
from experiments.use.theory import curvature
from experiments.use.env import sample, advance
from experiments.use.train import Model, rollout
from experiments.use.replay import commands, tasks


def test_independent_probe_loss_and_gradient():
    t = torch.tensor(0.6, dtype=torch.double, requires_grad=True)
    actions = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.double)
    q = t * actions + t.square() * actions.square()
    label = actions * 0.4
    expected = (q - q.mean() - label).square().mean()
    pair = torch.stack(
        [
            use_loss(*[v.reshape(1, 1) for v in [q[i], q[j], q[k], label[i]]])
            for i, j, k in product(range(3), repeat=3)
        ]
    ).mean()
    torch.testing.assert_close(pair, expected)
    torch.testing.assert_close(
        torch.autograd.grad(pair, t, retain_graph=True)[0],
        torch.autograd.grad(expected, t)[0],
    )
    assert (q[:, None] - q - label[:, None]).square().mean() > expected


def test_derivative_and_saddle():
    c = curvature()
    assert c.query("h==10 and mode=='pure' and strength==.05").formula.item() < 0
    assert c.query("mode=='misaligned' and strength>0").gradient.min() > 0.01
    w = torch.tensor([[[1.0], [0.0]]], dtype=torch.double, requires_grad=True)
    C = torch.eye(2, dtype=torch.double)[None]
    U = torch.tensor([[[0.0], [1.0]]], dtype=torch.double)
    D = decoder(w, C, U)
    assert D.item() == 0
    assert not torch.autograd.grad(level(w, D.detach(), U, C).sum(), w)[0].any()
    assert torch.autograd.gradcheck(lambda p: decoder(p, C, U), w)


def test_predictor_parity_and_routing():
    d = sample(11000, "scarce", 0.25, 0, 2)
    m = Model([{"train": d}], [11000], 3, "biased")
    m.interaction()
    with torch.no_grad():
        m.cross.fill_(0.07)
    m.double()
    x, start, gs, goals, u, y, M, paths = tasks(11000, "scarce", 0.25)
    weights = {k: v[0].detach().numpy() for k, v in m.state_dict().items()}
    a = torch.tensor(u[:3].reshape(1, -1, 5, 2))
    start = (
        torch.tensor(np.repeat(x[:3], 32, axis=0), dtype=torch.double) @ m.encoder[0].T
    )
    result = rollout(m, start.detach()[None], a)
    np.testing.assert_allclose(
        commands(weights, x[:3], u[:3]),
        result.detach().numpy().reshape(3, 32, 3),
        atol=1e-10,
    )
    result.square().mean().backward()
    assert (
        m.encoder.grad is None and m.cross.grad.norm() > 0 and m.first.grad.norm() > 0
    )


def test_observation_only():
    def obs(d):
        return {k: d[k] for k in ("observations", "actions")}

    z = Targets(obs(sample(11001, "scarce", 0.3, 80, 4)), 11001)
    d = obs(sample(11001, "scarce", 0.3, 81, 256))
    v = z.estimate(d)
    np.testing.assert_allclose(v["full"].T @ v["full"], np.eye(2), atol=1e-8)
    assert v["cutoff"] > 0


def test_switch_persistence():
    v = np.zeros((1, 8))
    v[:, 6] = 2.0
    for case, phi in (("variable", 0.2), ("slow", 0.995)):
        x = advance(v, np.array([[1.0, 0.0]]), 0.1, np.zeros_like(v), case)
        for i in range(4):
            x = advance(x, np.zeros((1, 2)), 0.1, np.zeros_like(v), case)
        np.testing.assert_allclose(x[0, 4], 0.9 * phi**4)
        np.testing.assert_allclose(x[0, 2], 0.35 * 0.995**4)
