"""Check exact finite path steps and an empirical full two-history matrix program."""

from .mechanism import *
from mh_peira_svreg.adaptive import polar
from scipy.optimize import minimize


def mat(y):
    a, b, c = y[:3]
    return np.array([[a, b], [b, c]])


def features(h):
    return np.array([h[..., 0, 0], h[..., 0, 1] + h[..., 1, 0], h[..., 1, 1]]).T


def path(u, f, v, a, d, j, l):
    # Move one axis at a time. Affine loss increments in free object fraction.
    x = np.linspace(np.sin(0.01) ** 2, 0.75, 257)
    w = np.concatenate([u, f * np.cos(0.01) + v * np.sin(0.01)], axis=1)
    out = []
    for i in range(2):
        B = np.tile(w, (len(x), 1, 1))
        B[:, :, i + 2] = (
            np.sqrt(x[:, None]) * v[:, i] + np.sqrt(1 - x[:, None]) * f[:, i]
        )
        wt = B.transpose(0, 2, 1)
        T = wt @ a @ B
        base = (
            -np.square(T).sum((1, 2))
            - np.square(wt @ d).sum((1, 2))
            - beta * np.trace(T, axis1=1, axis2=2)
        )
        H = beta * features(j.T @ B @ wt @ l)
        out.append(-np.diff(np.c_[base, H], axis=0) / np.diff(x)[:, None])
        w = B[-1]
    return np.array(out), w


def solve(rates, j, l, v):
    # Concave minimum of affine scores. Eigenvalue inequalities for a 2x2 contraction.
    a = rates.reshape(-1, 4) / (0.01)
    cs = [h.T @ v for h in (j, l)]

    def con(y):
        m = mat(y)
        e = np.linalg.eigvalsh(m)
        return np.r_[
            e[0],
            1 - e[-1],
            [
                1 - 100 * np.linalg.norm(m @ z) ** 2 / np.linalg.norm(z) ** 2
                for z in cs
            ],
            a @ np.r_[1, y[:3]] - y[-1],
        ]

    m = minimize(
        lambda y: -y[-1],
        [0.05, 0, 0.05, -100],
        constraints=dict(type="ineq", fun=con),
        method="SLSQP",
        options={"ftol": 1.0e-10, "maxiter": 200},
    )
    if not m.success or min(con(m.x)) < -1.0e-7:
        return np.zeros((2, 2)), False
    return mat(m.x), True


def run():
    rows = []
    tilts = []
    for seed in range(18200, 18264):
        saved = np.load(E / "cal" / f"{seed}.npz")
        d, j, l, h, t, r = law("asym")
        rng = np.random.default_rng(seed + 909)
        x = rng.normal(size=(65536, 6))
        a = rng.normal(size=(len(x), 2))
        z = rng.normal(size=(len(x), 2))
        y = (
            x @ A
            + a @ (d.T - p * V)
            + (np.square(x @ (U - V).T).sum(1, keepdims=True) < -4 * np.log(0.95))
            * a
            @ V
            + z @ t.T
            + rng.normal(size=x.shape) @ r.T
        )
        hist = x @ j + z @ h.T
        h0 = np.c_[x, a]
        coeff = np.linalg.lstsq(h0, y, rcond=None)[0].T
        for key in ("exact", "estimated"):
            if key == "exact":
                u, v, f = U.T, V.T, F.T
                params = (A, d, j, l)
            else:
                u = saved["arms"][-1]
                off = np.eye(6) - u @ u.T
                q = polar(off @ saved["rel"])
                v = polar(q @ q.T @ saved["direct"])
                f = polar((off - v @ v.T) @ coeff[:, 6:])
                params = (
                    coeff[:, :6],
                    coeff[:, 6:],
                    x.T @ hist / len(x),
                    y.T @ hist / len(x),
                )
            rates, w = path(u, f, v, *params)
            truth, _ = path(u, f, v, A, d, j, l)
            m, ok = solve(rates, *params[-2:], v)
            # Same paths and estimator for mean and minimum.
            avg, avgok = solve(rates.mean((0, 1), keepdims=True), *params[-2:], v)
            for method, mask, passed in [
                ("H1", np.zeros((2, 2)), True),
                ("mean", avg, avgok),
                ("CPA", m, ok),
            ]:
                est = rates @ np.r_[1, mask[0], mask[1, 1]]
                real = truth @ np.r_[1, mask[0], mask[1, 1]]
                trigger = passed and est.min() > 0
                finish = w if trigger else np.c_[u, np.cos(0.01) * f + np.sin(0.01) * v]
                low = np.linalg.svd(V @ finish[:, 2:], compute_uv=False).min() ** 2
                rows.append(
                    dict(
                        seed=seed,
                        case=key,
                        method=method,
                        success=passed,
                        selected=trigger,
                        empirical=est.min(),
                        true_rate=real.min(),
                        valid=trigger and real.min() > 0,
                        low=low,
                        both=low > cut,
                    )
                )
    pd.DataFrame(rows).to_csv(E / "path.csv", index=False)

    # Paired anti-symmetric and unrestricted oblique seeds. Full horizontal updates.
    for mode in ["F", "V", "pilot"]:
        for s in range(64):
            angle = np.deg2rad(np.random.default_rng(s + 18700).uniform(-2, 2, 2))[
                :, None
            ]
            u0 = U * np.cos(angle) + (F if mode == "F" else V) * np.sin(angle)
            if mode == "pilot":
                u0 = np.load(E / "cal" / f"{s+18200}.npz")["arms"][-1].T
            for mask, rf in [("H1", 0), ("ideal", 0.2)]:
                predicted = (
                    bool((margin(0.402, rf, 0, angle) < 0).all())
                    if mode == "F"
                    else None
                )
                tilts.append([mode, s, mask, predicted, u0, rf])
    from .controlled import dev, torch, retract
    from .transfer import receipt
    import json

    (E / "path_device.json").write_text(json.dumps(receipt()))
    arm = dev([t[4] for t in tilts])
    a = dev(A)
    d = dev(law("sym")[0])
    k = dev([t[5] * F.T @ F for t in tilts])
    w = retract(
        torch.cat(
            [arm, dev(np.cos(0.01) * F + np.sin(0.01) * V).expand(len(arm), 2, 6)], 1
        ),
        arm,
    )
    head = torch.cat([w @ a @ w.mT, w @ d], 2)
    for i in range(1600):
        w.requires_grad_()
        head.requires_grad_()
        target = torch.cat([w @ a @ w.mT, w @ d], 2)
        loss = ((head - 2 * target) * head).sum() - beta * ((w @ (a - k)) * w).sum()
        g, h = torch.autograd.grad(loss, (w, head))
        with torch.no_grad():
            head = head - 0.2 * h
            w = retract(w - 0.2 * (g - (g @ w.mT) @ w), arm)
    low = torch.linalg.svdvals(w[:, 2:, 2:4])[:, 1].square().cpu().numpy()
    pd.DataFrame(
        [r[:4] + [x, x > cut] for r, x in zip(tilts, low)],
        columns="mode seed method predicted low both".split(),
    ).to_csv(E / "tilt.csv", index=False)


if __name__ == "__main__":
    run()
