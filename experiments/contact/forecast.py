"""Frozen latent forecast. Fit using only observations and logged actions."""

from .target import SEEDS, setup, folder, E
from experiments.preservation.bank import receipt
from mh_peira_svreg.contact_response import prefix, predict
import torch, numpy as np, pandas as pd, time, json
from torch import nn
from sklearn.metrics import average_precision_score

names = ["direct", "uniform", "weighted", "sampled"]
models = ["C10", "H10"]


def windows(d, t):
    x = d["observations"].astype(float)
    ix = np.arange(0, 124, 8)
    j = ix[:, None] + np.arange(5)
    target = t.data(d)[-1].reshape(len(x), 128, 4)
    return (
        x[:, ix].reshape(-1, 32),
        d["actions"][:, j].reshape(-1, 5, 2).astype(float),
        target[:, j].reshape(-1, 5, 4),
        (x[:, ix + 5] @ t.U).reshape(-1, 2),
        d["contacts"][:, j].reshape(-1, 5),
    )


def tt(a):
    return torch.as_tensor(a, dtype=torch.float32, device="cuda")


class Heads(nn.Module):
    def __init__(self, s):
        super().__init__()
        rng = np.random.default_rng(s + 355000)
        for j, (k, l) in enumerate([(20, 64), (64, 64), (64, 4)]):
            self.register_parameter(
                "W" + str(j),
                nn.Parameter(
                    tt(np.tile(rng.normal(size=(1, k, l)) / np.sqrt(k), (8, 1, 1)))
                ),
            )
            self.register_parameter("b" + str(j), nn.Parameter(tt(np.zeros((8, 1, l)))))

    def forward(self, x):
        h = x.flatten(1, 2)
        for i in range(3):
            h = h @ getattr(self, "W" + str(i)) + getattr(self, "b" + str(i))
            if i < 2:
                h = h.tanh()
        return h.view(8, -1, 5, 4)


def features(x, a, par):
    z = (x @ par["W"] - par["mu"]) / par["scale"]
    # Direct head may see the current command. Its peers see only its prefix.
    h = torch.stack([prefix(z[j], a) for j in range(2)]).repeat_interleave(4, 0)
    return torch.cat([h, par["is_direct"] * a], -1)


def endpoints(net, f, a, par):
    J = net(f)
    mult = ((J.view(8, -1, 5, 2, 2) + par["D"]) * a[..., None, :]).sum(-1)
    generic = J.view(8, -1, 5, 2, 2).mean(-2)
    inc = torch.where(par["is_direct"].bool(), generic, mult)
    start = f[:, :, 0, :3] @ par["decoder"] + par["bias"]
    return start * par["phi"] ** 5 + (inc * par["powers"]).sum(2), J


def fit():
    assert json.loads((E / "target.json").read_text())["passed"]
    (E / "forecast_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    out = E / "heads"
    out.mkdir(exist_ok=True)
    audit, curves, train = [], [], []
    for i, s in enumerate(SEEDS):
        tic = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        gen, t, n, r = setup(i)
        W = np.stack([np.load(folder / (m + ".npz"))["encoder"][i].T for m in models])
        folds = [gen(j, 256) for j in [195, 196]]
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
        level = np.concatenate([d["observations"].astype(float) @ t.U for d in folds])
        phi = np.clip(
            (level[:, :-1] * level[:, 1:]).sum() / (level[:, :-1] ** 2).sum(), 0, 1
        )
        par = dict(
            W=tt(W),
            mu=tt(mu),
            scale=tt(scale),
            phi=tt(phi),
            D=tt(t.D.T),
            bias=tt(start.mean(0)),
            decoder=tt(dec).repeat_interleave(4, 0),
            powers=tt(phi ** np.arange(4, -1, -1)[:, None]),
            is_direct=tt(np.array([1, 0, 0, 0] * 2)[:, None, None, None]),
        )
        f = features(tt(x), tt(a), par)
        weights = []
        for k in (0, 4):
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
            weights.append(1 + 3 * np.minimum(q / np.quantile(q, 0.95, axis=0), 1))
        rng = np.random.default_rng(s + 618800)
        common = rng.integers(len(x), size=(400, 256))
        ids = np.stack([common] * 8)
        wg = np.ones((8, len(x), 5))
        for k, w in zip([2, 6], weights):
            wg[k] = w / w.mean()
            # Resample complete windows proportional to the mean prefix weight.
            ids[k + 1] = rng.choice(
                len(x), size=common.shape, p=w.mean(1) / w.mean(1).sum()
            )
        ids = torch.as_tensor(ids, device="cuda")
        wg, a, y, end = map(tt, (wg, a, y, end))
        net = Heads(s)
        opt = torch.optim.Adam(net.parameters(), lr=0.003)
        ix = torch.arange(8, device="cuda")[:, None]
        for j in range(400):
            jj = ids[:, j]
            mean, J = endpoints(net, f[ix, jj], a[jj], par)
            l1 = ((mean - end[jj]) ** 2).sum(-1).mean(1)
            l2 = (((J - y[jj]) ** 2).sum(-1) * wg[ix, jj]).mean((1, 2))
            loss = torch.where(par["is_direct"].view(-1).bool(), l1, l2)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
            if (j + 1) % 50 == 0:
                for k, v in enumerate(loss.tolist()):
                    train.append(
                        dict(
                            seed=s,
                            model=models[k // 4],
                            method=names[k % 4],
                            step=j + 1,
                            loss=v,
                        )
                    )
        with torch.no_grad():
            for o in (197, 198, 199):
                X, A, Y, V, C = windows(gen(o, 128), t)
                F = features(tt(X), tt(A), par)
                mean, J = endpoints(net, F, tt(A), par)
                err = (mean - tt(V)).norm(dim=-1)
                if o == 197:
                    # Gaussian quasi-MLE with fixed conditional mean and scalar scale.
                    par["sd"] = (err.square().mean(1) / 2).sqrt().clamp_min(0.001)
                elif o == 198:
                    # Reject low-confidence forecasts. Select coverage on logged,
                    # observable endpoint errors relative to the static observation.
                    ref = tt(np.linalg.norm(X @ t.U - V, axis=1))
                    strength = (mean - tt(X @ t.U)).norm(dim=-1)
                    thresholds = torch.quantile(
                        strength, tt([0, 0.25, 0.5, 0.75, 1]), dim=1
                    )
                    risks = torch.where(
                        strength[None] > thresholds[:, :, None], err, ref
                    ).mean(2)
                    par["threshold"] = thresholds[risks.argmin(0), ix.ravel()]
                else:
                    for k in range(8):
                        er = err[k].cpu().numpy()
                        sd = par["sd"][k].item()
                        desc = dict(seed=s, model=models[k // 4], method=names[k % 4])
                        audit.append(
                            dict(
                                **desc,
                                error=er.mean(),
                                contact=er[C[:, 0]].mean(),
                                free=er[~C[:, 0]].mean(),
                                nll=np.log(2 * np.pi * sd**2)
                                + np.mean(er**2) / (2 * sd**2),
                                sd=sd,
                                phi=phi,
                                threshold=par["threshold"][k].item(),
                                seconds=time.perf_counter() - tic,
                                peak_mb=torch.cuda.max_memory_allocated() / 2**20,
                            )
                        )
                        if k % 4 == 0:
                            continue
                        for j in range(5):
                            value = J[k, :, j].cpu().numpy()
                            amp = np.linalg.norm(value, axis=1)
                            q = C[:, j]
                            for b, idx in enumerate(
                                np.array_split(np.argsort(amp), 10)
                            ):
                                curves.append(
                                    dict(
                                        **desc,
                                        horizon=j + 1,
                                        bin=b + 1,
                                        rate=q[idx].mean(),
                                        score=amp[idx].mean(),
                                        ap=average_precision_score(q, amp),
                                        risk=np.mean(
                                            ((value[idx] - Y[idx, j]) ** 2).sum(1)
                                        ),
                                    )
                                )
            np.savez_compressed(
                out / f"{s}.npz",
                **{
                    k: v.detach().cpu().numpy()
                    for k, v in {**par, **net.state_dict()}.items()
                },
            )
        for path, rows in [
            ("forecast", audit),
            ("horizon", curves),
            ("training", train),
        ]:
            pd.DataFrame(rows).to_csv(E / (path + ".csv"), index=False)
        print(s, round(time.perf_counter() - tic, 2), flush=True)


if __name__ == "__main__":
    fit()
