"""Four matched prefix heads with conditional scales and direct/signed cost controls."""

from experiments.joint.geometry import setup, folder, SEEDS
from .common import E
from mh_peira_svreg.budget import gain, goal_losses, sample_weights
from experiments.contact.forecast import windows, tt, Heads, models, receipt
from mh_peira_svreg.contact_response import predict, quad, ridge
import torch, numpy as np, pandas as pd, json, time
from sklearn.metrics import average_precision_score

names = ["direct", "interaction", "weighted", "signed", "joint", "direct_cost"]


def features(x, a, par):
    from mh_peira_svreg.contact_response import prefix

    z = (x @ par["W"] - par["mu"]) / par["scale"]
    h = torch.stack([prefix(v, a) for v in z]).repeat_interleave(4, 0)
    return torch.cat([h, par["direct"] * a], -1)


def endpoints(net, f, a, p):
    j = net(f)
    response = (j.view(8, -1, 5, 2, 2) + p["D"] * p["offset"]) * a[..., None, :]
    inc = torch.where(
        p["direct"].bool(), j.view(8, -1, 5, 2, 2).mean(-2), response.sum(-1)
    )
    start = f[:, :, 0, :3] @ p["decoder"] + p["bias"]
    mean = start * p["phi"] ** 5 + (inc * p["powers"]).sum(2)
    return mean, j, start


def head_input(f, a, mean, start, goal):
    n = f.size(1)
    return torch.cat(
        [
            f[:, :, 0, :3],
            a.flatten(1)[None].expand(8, n, -1),
            mean,
            start,
            goal[None].expand(8, n, -1),
            (goal - mean).norm(dim=-1, keepdim=True),
        ],
        -1,
    )


class CostHeads(Heads):
    def forward(self, x):
        v = x.flatten(1, 2)
        for j in range(3):
            v = v @ getattr(self, "W" + str(j)) + getattr(self, "b" + str(j))
            if j < 2:
                v = v.tanh()
        return v.reshape(*x.shape[:3], 4)


def auxiliary(net, f, a, mean, start, goal, p):
    # No goal in the endpoint scale or movement head.
    v = head_input(f, a, mean, start, goal)
    zero = v.clone()
    zero[:, :, 17:] = 0
    q = net(torch.stack([zero, v], 2))
    sd = q[:, :, 0, 0].clamp(-4, 1.5).exp()
    movement = q[:, :, 0, 1]
    u = torch.cat([f[:, :, 0, :3], goal[None].expand(8, -1, -1)], 2)
    b = quad(u.reshape(-1, 5)).view(8, -1, 21) @ p["baseline"]
    return sd, movement, b.squeeze(-1) + q[:, :, 1, 2], b.squeeze(-1)


def offsets(x, s):
    rng = np.random.default_rng(s)
    angle = rng.uniform(-np.pi, np.pi, len(x))
    return x + 0.5 * np.c_[np.cos(angle), np.sin(angle)]


def measured(d, V):
    x = d["observations"].astype(float)
    j = np.arange(0, 124, 8)
    return np.linalg.norm((x[:, j + 5] - x[:, j]) @ V, axis=-1).ravel()


def increments(d, t):
    rows = np.arange(0, 124, 8)[:, None] + np.arange(5)
    return t.data(d)[2].reshape(-1, 128, 2)[:, rows].reshape(-1, 5, 2)


def fit(new):
    global E, names
    from .common import E as root

    E = root / ("new" if new else "old")
    E.mkdir(exist_ok=True)
    if new:
        names = ["residual", "sampled", "separate", "paired"]
    (E / "forecast_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    out = E / "heads"
    out.mkdir(exist_ok=True)
    rows, curves, logs = [], [], []
    for i, s in enumerate(SEEDS):
        tic = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        gen, t, n, r = setup(i)
        W = np.stack([np.load(folder / (m + ".npz"))["encoder"][i].T for m in models])
        folds = [gen(j, 256) for j in [313, 314]]
        x, a, y, end, c = [
            np.concatenate(v) for v in zip(*[windows(d, t) for d in folds])
        ]
        z = x @ W
        mu = z.mean(1, keepdims=True)
        scale = z.std(1, keepdims=True)
        zn = (z - mu) / scale
        start = x @ t.U
        dec = np.stack(
            [np.linalg.lstsq(v, start - start.mean(0), rcond=None)[0] for v in zn]
        )
        lvl = np.concatenate([d["observations"].astype(float) @ t.U for d in folds])
        phi = np.clip((lvl[:, :-1] * lvl[:, 1:]).sum() / (lvl[:, :-1] ** 2).sum(), 0, 1)
        # Observable dominant action span for the movement proxy.
        raw = np.concatenate(
            [
                np.diff(d["observations"].astype(float), axis=1).reshape(-1, 32)
                for d in folds
            ]
        )
        acts = np.concatenate([d["actions"].reshape(-1, 2) for d in folds])
        V = np.linalg.qr(np.linalg.lstsq(acts, raw, rcond=None)[0].T)[0]
        goal = offsets(start, s + 831000)
        baseline = np.stack(
            [
                ridge(
                    quad(np.c_[v, goal]),
                    np.linalg.norm(end - goal, axis=1, keepdims=True),
                )
                for v in zn
            ]
        )
        p = dict(
            W=tt(W),
            mu=tt(mu),
            scale=tt(scale),
            phi=tt(phi),
            D=tt(t.D.T),
            bias=tt(start.mean(0)),
            decoder=tt(dec).repeat_interleave(4, 0),
            powers=tt(phi ** np.arange(4, -1, -1)[:, None]),
            direct=tt(np.array([1, 0, 0, 0] * 2)[:, None, None, None]),
            offset=tt(np.array([0, 0, 1, 1] * 2)[:, None, None, None, None]),
            baseline=tt(baseline).repeat_interleave(4, 0),
            V=tt(V),
        )
        if new:
            p["offset"].fill_(1)
            p["direct"].zero_()
            residual = np.concatenate([increments(d, t) for d in folds])
            strength = []
            for train, test in [(1, 0), (0, 1)]:
                xx, aa, yy, _ = t.data(folds[train])
                strength.append(
                    np.linalg.norm(
                        gain(
                            xx @ t.P, aa, yy, x[test * 4096 : (test + 1) * 4096] @ t.P
                        ),
                        axis=1,
                    )
                )
            prob, correction = sample_weights(np.concatenate(strength))
            rng2 = np.random.default_rng(s + 777211)
            samples = torch.as_tensor(
                rng2.choice(len(x), size=(400, 256), p=prob), device="cuda"
            )
            correction = tt(correction)
            residual = tt(residual)
            Gpair = tt(np.stack([goal, 2 * start - goal], axis=1))
            draws = tt(rng2.normal(size=(400, 256, 4, 2)))
            draws = torch.cat([draws, -draws], 2)
        f = features(tt(x), tt(a), p)
        wg = np.ones((8, len(a), 5))
        for k in (2, 6):
            strength = []
            for j in range(5):
                v = np.c_[f[k, :, 0, :3].cpu().numpy(), a[:, :j].reshape(len(a), -1)]
                oof = np.zeros_like(y[:, j])
                for tr, te in [
                    (slice(None, 4096), slice(4096, None)),
                    (slice(4096, None), slice(None, 4096)),
                ]:
                    oof[te] = predict(v[tr], y[tr, j], v[te])
                strength.append(np.linalg.norm(oof, axis=1))
            q = np.stack(strength, 1)
            w = 1 + 3 * np.minimum(q / np.quantile(q, 0.95, axis=0), 1)
            wg[k] = w / w.mean()
        rng = np.random.default_rng(s + 81400)
        wg, a, y, end = map(tt, (wg, a, y, end))
        net = Heads(s)
        aux = CostHeads(s + 262)
        for phase, model in enumerate([net, aux]):
            opt = torch.optim.Adam(model.parameters(), lr=0.003)
            if phase:
                train = gen(315, 512)
                X, A, Y, T, _ = windows(train, t)
                A = tt(A)
                F = features(tt(X), A, p)
                with torch.no_grad():
                    M, _, S = endpoints(net, F, A, p)
                Vtrue = tt(measured(train, V))
                G = tt(offsets(X @ t.U, s + 841000))
                Y = tt(T)
            for step, ix in enumerate(
                torch.as_tensor(rng.integers(len(x), size=(400, 256)), device="cuda")
            ):
                if phase == 0 and new:
                    ids = ix[None].expand(8, -1).clone()
                    ids[1::4] = samples[step]
                    inp = f[torch.arange(8, device="cuda")[:, None], ids]
                    coeff = net(inp).reshape(8, -1, 5, 2, 2)
                    actions = a[ids][..., None, :]
                    dy = (coeff * actions).sum(-1)
                    score = (dy - residual[ids]).square().sum(-1).mean(-1)
                    begin = inp[:, :, 0, :3] @ p["decoder"] + p["bias"]
                    mean = begin * p["phi"] ** 5 + (
                        ((coeff + p["D"]) * actions).sum(-1) * p["powers"]
                    ).sum(2)
                    score = score + (mean - end[ids]).square().sum(-1)
                    separate, paired, _, _ = goal_losses(
                        mean[:, :, None] + 0.2 * draws[step], end[ix], Gpair[ix]
                    )
                    # Only uniform rows 2,3 use goal labels for these indices.
                    score[2::4] = score[2::4] + 0.25 * separate[2::4]
                    score[3::4] = score[3::4] + 0.25 * paired[3::4]
                    score[1::4] = score[1::4] * correction[samples[step]]
                    loss = score.mean(1)
                elif phase == 0:
                    mean, J, _ = endpoints(net, f[:, ix], a[ix], p)
                    mse = ((mean - end[ix]) ** 2).sum(-1).mean(1)
                    moment = (((J - y[ix]) ** 2).sum(-1) * wg[:, ix]).mean((1, 2))
                    loss = torch.where(p["offset"].flatten().bool(), moment, mse)
                else:
                    sd, mv, cost, b = auxiliary(
                        aux, F[:, ix], A[ix], M[:, ix], S[:, ix], G[ix], p
                    )
                    nll = 2 * sd.log() + ((M[:, ix] - Y[ix]) ** 2).sum(-1) / (
                        2 * sd.square()
                    )
                    loss = (
                        nll
                        + (mv - Vtrue[ix]).square()
                        + (cost - (Y[ix] - G[ix]).norm(dim=-1)).square()
                    ).mean(1)
                opt.zero_grad(set_to_none=True)
                loss.sum().backward()
                opt.step()
                if (step + 1) % 100 == 0:
                    for k, v in enumerate(loss.tolist()):
                        logs.append(
                            dict(
                                seed=s,
                                phase=phase,
                                model=models[k // 4],
                                method=names[k % 4],
                                step=step + 1,
                                loss=v,
                            )
                        )
        with torch.no_grad():
            for o in (316, 317):
                X, A, Y, V0, C = windows(gen(o, 128), t)
                G = tt(offsets(X @ t.U, s + o * 3111))
                F = features(tt(X), tt(A), p)
                M, J, S = endpoints(net, F, tt(A), p)
                sd, mv, cost, b = auxiliary(aux, F, tt(A), M, S, G, p)
                err = (M - tt(V0)).norm(dim=-1)
                target = (tt(V0) - G).norm(dim=-1)
                if o == 316:
                    p["margin"] = torch.quantile((cost - target).abs(), 0.9, dim=1)
                rng3 = np.random.default_rng(s + 671900)
                eps = tt(rng3.normal(size=(32, 2)))
                paired_goals = torch.stack([G, 2 * tt(X @ t.U) - G], 1)
                ind, contrast, pr, truth = goal_losses(
                    M[:, :, None] + sd[:, :, None, None] * torch.cat([eps, -eps]),
                    tt(V0),
                    paired_goals,
                )
                cost_draw = pr[..., 0]
                if o == 316:
                    p["logged"] = torch.quantile(
                        (cost_draw - target).abs(), 0.90, dim=1
                    )
                    continue
                inc = tt(increments(gen(o, 128), t))
                err_action = (
                    ((J.reshape(8, -1, 5, 2, 2) * tt(A)[..., None, :]).sum(-1) - inc)
                    .square()
                    .sum(-1)
                )
                for k in range(8):
                    er = err[k].cpu().numpy()
                    desc = dict(seed=s, model=models[k // 4], method=names[k % 4])
                    rows.append(
                        dict(
                            **desc,
                            error=er.mean(),
                            contrast=float(contrast[k].mean()),
                            individual=float(ind[k].mean()),
                            direction=float(
                                (
                                    (pr[k, :, 1] - pr[k, :, 0])
                                    * (truth[:, 1] - truth[:, 0])
                                    > 0
                                )
                                .float()
                                .mean()
                            ),
                            contact=er[C[:, 0]].mean(),
                            free=er[~C[:, 0]].mean(),
                            nll=float(
                                (
                                    np.log(2 * np.pi)
                                    + 2 * sd[k].log()
                                    + err[k].square() / (2 * sd[k].square())
                                ).mean()
                            ),
                            cost_mse=float((cost[k] - target).square().mean()),
                            base_mse=float((b[k] - target).square().mean()),
                            seconds=time.perf_counter() - tic,
                            peak=torch.cuda.max_memory_allocated() / 2**20,
                        )
                    )
                    if not new and k % 4 < 2:
                        continue
                    for j in range(5):
                        v = J[k, :, j].cpu().numpy()
                        q = C[:, j]
                        amp = np.linalg.norm(v, axis=1)
                        curves.append(
                            dict(
                                **desc,
                                horizon=j + 1,
                                rate=q.mean(),
                                increment=float(err_action[k, :, j].mean()),
                                contact_risk=float(err_action[k, :, j][q].mean()),
                                ap=average_precision_score(q, amp),
                                risk=np.mean(((v - Y[:, j]) ** 2).sum(1)),
                                high=q[amp >= np.quantile(amp, 0.9)].mean(),
                            )
                        )
            np.savez_compressed(
                out / f"{s}.npz",
                **{
                    k: v.detach().cpu().numpy()
                    for k, v in {
                        **p,
                        **net.state_dict(),
                        **{"aux" + k: v for k, v in aux.state_dict().items()},
                    }.items()
                },
            )
        for path, data in [("forecast", rows), ("training", logs), ("horizon", curves)]:
            pd.DataFrame(data).to_csv(E / (path + ".csv"), index=False)
        print(s, round(time.perf_counter() - tic, 2), flush=True)


if __name__ == "__main__":
    fit(False)
    fit(True)
