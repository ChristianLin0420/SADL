from itertools import product
import pytest
import torch
from mh_peira_svreg.margin import project, common, costs, margins, robust, risks


def test_exhaustive():
    y = torch.tensor(list(product([0.0, 1.0], repeat=4))).reshape(-1, 2, 2)
    c = costs(y)
    for ab in product([0, 1], repeat=2):
        a, b = ab
        own = y[:, 0, a] + y[:, 1, b]
        other = y[:, 0, b] + y[:, 1, a]
        peak = y.amax(-1).sum(1)
        best = torch.maximum(own, other)
        torch.testing.assert_close(
            c[:, :, 2 * a + b], torch.stack([peak - best, best - own], 1)
        )
    for score in product([-1.0, 0.0, 1.0], repeat=4):
        s = torch.tensor(score).view(1, 2, 2).expand_as(y)
        j = s.argmax(-1)
        r = c[torch.arange(len(y)), :, 2 * j[:, 0] + j[:, 1]] / 2
        assert (risks(s, c, 0.05) >= r).all()
        assert (robust(s, c, 0) >= r).all()


def test_shift():
    torch.manual_seed(78)
    s = torch.randn(80, 2, 9, requires_grad=True)
    y = torch.randint(2, s.shape).float()
    y[:5] = 0
    c = costs(y)
    j = (s + 0.4 * torch.rand_like(s) - 0.2).argmax(2)
    assert (
        robust(s, c, 0.2) >= c[torch.arange(80), :, 9 * j[:, 0] + j[:, 1]] / 2
    ).all()
    l = risks(s, c, 0.1)
    torch.testing.assert_close(l, risks(s.flip(1), costs(y.flip(1)), 0.1))
    torch.testing.assert_close(l, risks(s.flip(2), costs(y.flip(2)), 0.1))
    l.sum().backward()
    assert s.grad.isfinite().all() and not s.grad[:5].any()


def test_common():
    torch.manual_seed(909)
    a, b = [torch.randn(9, 32, dtype=torch.double) for _ in range(2)]
    g, t = common(project(a), project(b))
    assert 0 <= t <= 1 and not g[:, :16].any()
    for h in [a, b]:
        assert (h * g).sum() >= g.square().sum() - 1e-10
    for h in [a, -a, 0 * a]:
        k, t = common(a, h)
        torch.testing.assert_close(k, a if h is a else 0 * a)
    with pytest.raises(ValueError):
        costs(torch.rand(4, 2, 9))


def test_sharp_box():
    from mh_peira_svreg.margin import worst_regret

    torch.manual_seed(72)
    y = torch.randint(2, (100, 2, 3)).float()
    s = torch.randint(6, y.shape).float() / 4
    c = costs(y)
    for r in [0, 0.125, 0.25, 0.5]:
        w = worst_regret(s, y, r)
        assert (w <= robust(s, c, r).sum(1)).all()
        vals = []
        for corners in product([-r, r], repeat=6):
            t = s + torch.tensor(corners).view(1, 2, 3)
            vals.append(
                y.masked_fill(t < t.amax(2, keepdim=True), torch.inf).amin(2).mean(1)
            )
        torch.testing.assert_close(w, y.amax(2).mean(1) - torch.stack(vals).amin(0))
