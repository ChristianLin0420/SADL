"""Episode-split, randomized-bank policy-value experiment. GPU 0 only."""

import time, json
import numpy as np
import pandas as pd
import torch
from experiments.preservation.bank import receipt
from experiments.use.env import sample
from mh_peira_svreg.override import features, fit_ridge, fit_scale, policies, value
from .screen import E, OLD

LEVELS = [0.0, 0.125, 0.25, 0.5, 1.0, float("inf")]
MODELS = ["H10", "C10", "H1", "C00"]
FOLDER = OLD / "models" / "scarce_11200_dev"


def generate_bank(s, r, U, offset, n):
    data = sample(s, "scarce", r, offset, n)
    # 16 disjoint action segments from each episode.
    origin = np.arange(0, 128, 8)
    x = data["observations"][:, origin].reshape(-1, 32)
    end = data["observations"][:, origin + 5].reshape(-1, 32)
    logged = data["actions"][:, origin[:, None] + np.arange(5)].reshape(-1, 5, 2)
    rng = np.random.default_rng(400000000 + offset * 100000 + s)
    ang = rng.uniform(-np.pi, np.pi, len(x))
    goal = x + 0.5 * np.c_[np.cos(ang), np.sin(ang)] @ U.T
    u = rng.standard_normal((len(x), 32, 5, 2))
    j = rng.integers(0, 32, len(x))
    u[np.arange(len(x)), j] = logged
    y = np.linalg.norm((end - goal) @ U, axis=-1)
    return [
        torch.as_tensor(a, device="cuda", dtype=torch.long if a is j else torch.float64)
        for a in [x, goal, u, j, y]
    ]


def collect(w, batch, B=None):
    x, g, u, j, y = batch
    xx = []
    rr = []
    for i in range(0, len(x), 1024):
        sl = slice(i, i + 1024)
        raw, phi = features(w, x[sl], g[sl], u[sl])
        if B is None:
            xx.append(phi[torch.arange(len(raw), device=x.device), j[sl]])
        else:
            rr.append(raw)
            xx.append((phi @ B).clamp_min(0))
    return (torch.cat(rr), torch.cat(xx)) if rr else torch.cat(xx)


@torch.no_grad()
def main():
    dev = receipt()
    assert not json.loads((E / "gate.json").read_text())["launch"]
    ft = dict(np.load(OLD / "scarce_11200.npz"))
    weights = {m: dict(np.load(FOLDER / (m + ".npz"))) for m in MODELS}
    assert ft["active"].all()
    rows = []
    tic = time.time()
    out = E / "calibrators"
    out.mkdir(exist_ok=True)
    for i, r in enumerate(ft["radius"]):
        s = 11200 + i
        U = ft["full0"][i]
        batches = [
            generate_bank(s, r, U, o, n)
            for o, n in [(121, 512), (122, 256), (123, 512), (124, 1024)]
        ]
        for m in MODELS:
            w = {
                k: torch.as_tensor(v[i], device="cuda", dtype=torch.double)
                for k, v in weights[m].items()
            }
            B = fit_ridge(
                collect(w, batches[0]),
                batches[0][-1],
                torch.Generator(device="cuda").manual_seed(s + 5610000),
            )
            q, std = fit_scale(*collect(w, batches[1], B), *batches[1][-2:])
            saved = dict(
                beta=B.cpu().numpy(), cuts=q.cpu().numpy(), scale=std.cpu().numpy()
            )
            for name, batch in zip(["tune", "audit"], batches[2:]):
                raw, pred = collect(w, batch, B)
                j, y = batch[-2:]
                actions, ratio = policies(raw, pred, q, std, LEVELS)
                mu = pred.mean(-1)
                ix = torch.arange(len(raw), device=j.device)
                base = actions["whole"]
                ref = value(mu, j, y, base)
                for tag, c in actions.items():
                    est = value(mu, j, y, c)
                    delta = est - ref
                    ep = delta.reshape(-1, 16).mean(1)
                    plug = mu[ix, c] - mu[ix, base]
                    hits = c == j
                    rows.append(
                        dict(
                            seed=s,
                            model=m,
                            split=name,
                            policy=tag,
                            n=len(c),
                            episodes=len(ep),
                            matches=hits.sum().item(),
                            base_matches=(j == base).sum().item(),
                            changes=(c != base).sum().item(),
                            changed_matches=(hits & (c != base)).sum().item(),
                            projected=est.mean().item(),
                            difference=delta.mean().item(),
                            plugin=plug.mean().item(),
                            se=ep.std().item() / np.sqrt(len(ep)),
                            tail=delta.abs().quantile(0.995).item(),
                            maximum=delta.abs().max().item(),
                        )
                    )
                for key, arr in dict(
                    j=j,
                    y=y,
                    base=base,
                    alt=actions["ensemble"],
                    single=actions["single"],
                    ratio=ratio,
                    base_mu=mu[ix, base],
                    chosen_mu=mu[ix, actions["ensemble"]],
                    single_mu=mu[ix, actions["single"]],
                    logged_mu=mu[ix, j],
                ).items():
                    saved[name + "_" + key] = arr.cpu().numpy()
            np.savez_compressed(out / f"{s}_{m}.npz", **saved)
        print(s, round(time.time() - tic, 1), flush=True)
    pd.DataFrame(rows).to_csv(E / "logged.csv", index=False)
    (E / "device.json").write_text(
        json.dumps(
            dict(
                device=dev,
                seconds=time.time() - tic,
                peak_MB=torch.cuda.max_memory_allocated() / 2**20,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
