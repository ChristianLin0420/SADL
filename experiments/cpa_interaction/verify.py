"""Numerical auditing of the analytic claims and the two-view objective. CPU float64."""

import json
from pathlib import Path
import numpy as np
import torch
from mh_peira_svreg.interaction import alignment, preserve, Response
from mh_peira_svreg.mh_peira import direct_mh_peira_energy
from mh_peira_svreg.svreg import SVRegLoss


def check():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(752012)
    a = torch.randn(6, 2, 5, 3, requires_grad=True)
    y = torch.randn_like(a, requires_grad=True)
    loss, m = alignment(a, y)
    e = a - y
    delta = e[:, 1] - e[:, 0]
    dif = delta[:, :, None] - delta[:, None, :]
    torch.testing.assert_close(m["mixed"], dif.square().mean() / 8)
    torch.testing.assert_close(loss, (m["ordinary"] + 7 * m["mixed"]) / 4.5)
    common = torch.randn(6, 1, 5, 3)
    shift = torch.randn(6, 2, 1, 3)
    torch.testing.assert_close(m["mixed"], alignment(a + common + shift, y)[1]["mixed"])
    torch.testing.assert_close(loss, alignment(a + shift, y)[0])
    assert torch.autograd.gradcheck(lambda x: alignment(x, y)[0], a)
    loss.backward()
    assert y.grad is None and a.grad[:, 0].norm() > 0 and a.grad[:, 1].norm() > 0
    for dim in (1, 2):
        idx = torch.randperm(a.size(dim))
        torch.testing.assert_close(
            loss, alignment(a.index_select(dim, idx), y.index_select(dim, idx))[0]
        )
    ref = torch.randn(6, 3, 192, requires_grad=True)
    z = torch.randn_like(ref, requires_grad=True)
    j = preserve(ref, z)
    assert torch.equal(ref[:, :, :16], j[:, :, :16])
    h = Response(8)
    u = torch.randn(6, 32, 60)
    pred = h(j, u)
    val, _ = alignment(pred, torch.randn_like(pred))
    val.backward()
    assert ref.grad is None and z.grad[:, :, :16].abs().max() == 0
    assert all(z.grad[:, i, 16:].norm() > 0 for i in range(3))
    # Counterpart image cannot change the other row's forward predictions.
    v = j.clone()
    v[:, 1].add_(100)
    torch.testing.assert_close(h(v, u)[:, 0], pred[:, 0])
    for v in (a[:, :1], a[:, :, :1]):
        try:
            alignment(v, v)
        except ValueError:
            pass
        else:
            raise AssertionError
    rng = np.random.default_rng(752003)
    p = rng.normal(size=(500, 2, 32))
    u = rng.integers(2, size=p.shape)
    regret = u.max(2) - np.take_along_axis(u, p.argmax(2)[..., None], axis=2)[..., 0]
    e = p - u
    bound = 2**0.5 * np.linalg.norm(e - e.mean(2, keepdims=True), axis=2)
    assert (regret <= bound + 1e-9).all()
    # Shared rank-one score at a candidate. Exact H1 comparison through the solve.
    points = []
    seq = torch.randn(64, 8, 2)
    seq[:, :, 0] = seq[:, :, 0].cumsum(1) * 0.5
    seq[:, :, 1] = seq[:, :, 1].cumsum(1) * 0.24
    for t in [1.0, 4.0, 8.0]:
        for rho, contact, noise, joint in [
            (0, 1, 0, 0),
            (0.3, 1, 0, 0),
            (0, 0.25, 0, 0),
            (0, 1, 0.08, 0),
            (0, 1, 0, 1),
        ]:
            Y = torch.tensor(
                [[2.0, 0.0], [contact**0.5 * rho, contact**0.5 * (1 - rho**2) ** 0.5]]
            ) + noise * torch.tensor([[0.4, -0.3], [1.0, -0.8]])
            D = torch.diag(torch.tensor([1.0, t**0.5]))

            def f(theta):
                w = torch.stack([theta.cos(), theta.sin()])[:, None]
                v = D @ w
                profile = ((D @ Y - v @ (v.T @ D @ Y) / (v.T @ v)) ** 2).sum()
                if not joint:
                    return profile
                state = seq @ w
                return (
                    profile
                    + (state[:, 1:] - 0.8 * state[:, :-1]).square().mean()
                    + SVRegLoss(1)(state, directions=torch.ones(1, 1))
                    + 0.003 * direct_mh_peira_energy(state, (1,))
                )

            z = torch.tensor(0.0, requires_grad=True)
            d = torch.autograd.grad(f(z), z, create_graph=True)[0]
            dd = torch.autograd.grad(d, z)[0]
            eps = 1e-4
            fd = (f(z + eps) + f(z - eps) - 2 * f(z)) / eps**2
            torch.testing.assert_close(dd, fd.detach(), rtol=2e-6, atol=2e-6)
            if not (rho or noise or joint):
                assert (
                    abs(d.item()) < 1e-8
                    and abs(dd.item() - 2 * t * (4 - t * contact)) < 1e-8
                )
            points.append(
                dict(
                    t=t,
                    rho=rho,
                    contact=contact,
                    noise=noise,
                    joint=joint,
                    gradient=d.item(),
                    curvature=dd.item(),
                    fd=fd.item(),
                )
            )
    return dict(
        gradcheck=True,
        preserve=True,
        paired=True,
        regret_rows=int(regret.size),
        curves=points,
    )


if __name__ == "__main__":
    p = Path("docs/mh_peira/conditional/interaction/checks.json")
    p.write_text(json.dumps(check(), indent=2) + "\n")
    print("Checks passed")
