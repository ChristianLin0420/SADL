"""Float64 population calculations. Keep SG vector fields separate from Hessians."""

import numpy as np
import pandas as pd
import torch
from .train import E
from .pop import A, D, U, V, N, H, d, h, p, threshold, objective
from mh_peira_svreg.mh_peira import energy_from_moments
from mh_peira_svreg.theory import energy


def profile(angle, ratio, shared=False, sg=False, head=None, teacher=None):
    ten = lambda x: torch.as_tensor(x, dtype=torch.double)
    u, v, n, a, actions = map(ten, (U, V, N, A, D))
    w = torch.cat((u, n * angle.cos()[:, None] + v * angle.sin()[:, None]))
    if shared:
        actions = actions[:, :2] + actions[:, 2:]
    target = w.detach() if sg else w
    t = torch.cat((target @ a @ w.T, target @ actions), dim=1)
    b = t.detach() if sg else t
    if head is not None:
        b = head
    mse = 4 + (b * b - 2 * b * t).sum()
    if sg:
        return mse
    base = energy_from_moments(w @ (a + a.T) @ w.T, 2 * w @ w.T, 0.1)["energy"]
    return (
        mse
        + 0.1 * base
        + ratio * threshold * energy(w, ten(H if teacher is None else teacher))
    )


def run():
    rows, trajectories = [], []
    for ratio in (0, 0.5, 1, 1.5, 2):
        ang = torch.zeros(2, dtype=torch.double, requires_grad=True)
        w = np.vstack((U, N))
        head = torch.tensor(np.c_[w @ A @ w.T, w @ D], dtype=torch.double)
        fn = lambda a, b: profile(a, ratio, head=b)
        blocks = torch.autograd.functional.hessian(fn, (ang, head))
        scale = blocks[1][1].reshape(32, 32)
        link = blocks[0][1].reshape(2, 32)
        joint = torch.cat(
            (torch.cat((blocks[0][0], link), 1), torch.cat((link.T, scale), 1)), 0
        )
        schur = blocks[0][0] - link @ torch.linalg.solve(scale, link.T)
        curv = torch.autograd.functional.hessian(lambda a: profile(a, ratio), ang)
        assert torch.allclose(schur, curv, atol=1e-12)
        grad = lambda **kw: torch.autograd.grad(profile(ang, ratio, **kw), ang)[0][
            0
        ].item()
        sg = lambda a: torch.autograd.grad(profile(a, 0, sg=True), a)[0][0].item()
        eps = torch.tensor([1e-5, 0.0], dtype=torch.double, requires_grad=True)
        fd = (sg(eps) - sg(-eps)) / 2e-5
        rows.append(
            dict(
                ratio=ratio,
                critical=threshold,
                gradient=grad(),
                shared=grad(shared=True),
                sg_field_slope=fd,
                predicted=2 * d - ratio * threshold * h,
                curvature=curv[0, 0].item(),
                schur=schur[0, 0].item(),
                frozen=blocks[0][0][0, 0].item(),
                minimum=torch.linalg.eigvalsh(joint).min().item(),
            )
        )
        for init in (0.0, 0.01):
            for jointfit in (False, True):
                theta = init

                def moments(a):
                    s, c = np.sin(a), np.cos(a)
                    return np.array(
                        [0.5 + 0.3 * s * s, np.sqrt(0.35) * c, p * s]
                    ), np.array([0.6 * s * c, -np.sqrt(0.35) * s, p * c])

                b = moments(theta)[0]
                for j in range(2201):
                    x = np.sin(theta) ** 2
                    t, dt = moments(theta)
                    e = b - t if jointfit else np.zeros(3)
                    loss = (d * (1 - ratio) - 0.09 * x) * x + e @ e
                    g = (d * (1 - ratio) - 0.18 * x) * np.sin(2 * theta) - 2 * dt @ e
                    trajectories.append(
                        dict(
                            ratio=ratio,
                            init=init,
                            fit="joint" if jointfit else "profile",
                            step=j,
                            angle=theta,
                            object=x,
                            arm=1.0,
                            loss=loss,
                            gradient=g,
                            lag=np.linalg.norm(e),
                        )
                    )
                    theta -= 0.2 * g
                    b -= 0.4 * e
    pd.DataFrame(rows).to_csv(E / "curvature.csv", index=False)
    pd.DataFrame(trajectories).to_csv(E / "angles.csv.gz", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    run()
