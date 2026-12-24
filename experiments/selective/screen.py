"""Audit a single direction at archived checkpoints. No optimizer training."""

import json, torch
import pandas as pd
import numpy as np
from mh_peira_svreg.selective import (
    legs,
    fit,
    sym,
    history_product,
    moment,
    direct,
    auxiliary,
)
from mh_peira_svreg.allocation import CrossFit
from mh_peira_svreg.preservation import select_anchor
from mh_peira_svreg.residual_projection import action_history
from experiments.allocation.audit import moments, score
from experiments.use.env import sample
from experiments.rank.screen import E as OLD

E = OLD.parents[1] / "selective" / "evidence"


def T(x):
    return torch.as_tensor(x, dtype=torch.float64)


def obs(d):
    return T(d["observations"]), T(d["actions"])


def interval(x):
    x = np.asarray(x)
    v = np.random.default_rng(70811).choice(x, (30000, len(x))).mean(1)
    return dict(
        mean=float(x.mean()),
        low=float(np.quantile(v, 0.05)),
        lo=float(np.quantile(v, 0.025)),
        hi=float(np.quantile(v, 0.975)),
    )


def stats(H, X, Y):
    n = len(X)
    return sym(Y.T @ X) / n, (X.T @ X + Y.T @ Y) / n, H.T @ H / n


def angle(u, v):
    return float(
        torch.rad2deg(torch.acos(torch.linalg.svdvals(u.T @ v).clamp(0, 1))).max()
    )


def project(guard, W, g, base, probe):
    # As in CheckedAdam, project against both local halfspaces, then verify both constraints.
    err = guard.errors(W.T[None])[0]
    d = -g * 0.003 / g.norm()
    raw = d.clone()
    grad = [torch.autograd.grad(e, W, retain_graph=True)[0] for e in err]
    for _ in range(2):
        for e, a in zip(err.detach(), grad):
            d = d - a * ((a * d).sum() + e - 0.015).clamp_min(
                0
            ) / a.square().sum().clamp_min(1e-16)
    with torch.no_grad():
        for j in range(13):
            w = W + d / (2**j)
            hold = float(guard.errors(w.T[None]).max())
            if hold <= 0.01500001:
                val = probe(w)
                if val[0] >= base[0] - 0.001:
                    return (
                        val,
                        True,
                        hold,
                        float((w - W).norm()),
                        float(
                            torch.nn.functional.cosine_similarity(
                                d.flatten(), raw.flatten(), 0
                            )
                        ),
                    )
    return base, False, float(err.detach().max()), 0.0, 0.0


def run():
    torch.set_num_threads(1)
    rows = []
    updates = []
    for case in ("scarce", "random3", "background", "slow", "none", "joint"):
        folder = (
            OLD / "models" / f"{case}_11200_{'dev' if case=='scarce' else 'stress'}"
        )
        ft = dict(np.load(OLD / f"{case}_11200.npz"))
        weights = {
            m: np.load(folder / (m + ".npz"))["encoder"]
            for m in (["C10", "H10", "prefix"] if case == "scarce" else ["C10"])
        }
        for i, r in enumerate(ft["radius"]):
            s = 11200 + i

            def gen(o, n):
                return sample(s, case, r, o, n)

            F = [obs(gen(j, 128)) for j in [101, 102]]
            batch = gen(103, 64)
            arm, object_axis = T(batch["mixing"][:, :2]), T(batch["mixing"][:, 2:4])
            U = T(ft["full0"][i])
            P = U @ U.T
            Q = torch.eye(32) - P
            for h in [1, 5, 10]:
                H, X, Y = legs(*obs(batch), h)
                touch = (
                    torch.as_tensor(batch["contacts"][:, :-1])
                    .unfold(1, h, 1)
                    .any(-1)
                    .flatten()
                )
                factors = [fit(*d, h) for d in F]
                null = [fit(*d, h, True) for d in F]
                for group, mask in [
                    ("recent", touch),
                    ("free", ~touch),
                    ("all", torch.ones_like(touch)),
                ]:
                    if not mask.any():
                        continue
                    S, N, G = stats(H[mask], X[mask], Y[mask])
                    M = history_product(G, *factors)
                    sh = history_product(G, *null)

                    def trace(U, A):
                        return float((U.T @ A @ U).trace() / 2)

                    rows.append(
                        dict(
                            case=case,
                            seed=s,
                            h=h,
                            group=group,
                            count=int(mask.sum()),
                            active=int(ft["active"][i]),
                            angle=angle(U, object_axis),
                            obj=trace(object_axis, M),
                            arm=trace(arm, M),
                            obj_null=trace(object_axis, sh),
                            obj_all=trace(object_axis, S),
                            restored=trace(object_axis, M - Q @ M @ Q),
                            filtered=trace(U, M),
                            outside=float((Q @ M @ Q).trace()),
                            cross=float((P @ M @ Q).norm()),
                            leak=trace(arm, M - Q @ M @ Q),
                        )
                    )
            if case != "scarce":
                continue
            # S,N,M at the final loop iteration are full-sample, ten-lag quantities.
            train, a = obs(gen(0, 32))
            pre = T(weights["prefix"][i])
            anchor = select_anchor(
                (train[:, 10:-1] @ pre.T)[None], action_history(a[None], 10), [s]
            )
            guard = CrossFit(
                T(gen(4, 64)["observations"])[None],
                pre.T[None] @ anchor.selected,
                0.015,
            )
            f, t = [moments(gen(j, 128), 128) for j in [104, 105]]

            def probe(w):
                return score(w.detach().numpy().T, f, t)

            rand = torch.linalg.qr(T(np.random.default_rng(s).normal(size=(32, 2)))).Q
            projs = {
                "H1": S,
                "CPA": S - M,
                "selective": moment(S, M, U),
                "random": moment(S, M, rand),
                "shifted": moment(S, M, T(ft["shifted0"][i])),
                "shuffle": S - sh,
            }
            # Re-estimate EMA at fixed weights, without representing it as the archived training state.
            hist = []
            for j in range(0, 64, 4):
                sl = slice(j * 118, (j + 4) * 118)
                ss, nn, gg = stats(H[sl], X[sl], Y[sl])
                hist.append((ss, nn, history_product(gg, *factors)))
            for name, arr in weights.items():
                w = T(arr[i]).requires_grad_()
                base = probe(w)
                for key, mat in projs.items():
                    grad = torch.autograd.grad(direct(w, mat, N), w)[0]
                    alt = grad
                    if key in ["CPA", "selective"]:
                        for j, (ss, nn, mm) in enumerate(hist):
                            v = moment(ss, mm, U if key == "selective" else None)
                            eta = (
                                1
                                if j == 0
                                else 0.05 + 0.45 * 0.5 * (1 + np.cos(np.pi * j / 16))
                            )
                            es = v if j == 0 else torch.lerp(es, v, eta)
                            en = nn if j == 0 else torch.lerp(en, nn, eta)
                        alt = torch.autograd.grad(auxiliary(w, mat, N, es, en), w)[0]
                    for kind, g in (
                        [("direct", grad), ("ema", alt)]
                        if key in ["CPA", "selective"]
                        else [("direct", grad)]
                    ):
                        val, ok, err, step, cos = project(guard, w, g, base, probe)
                        updates.append(
                            dict(
                                seed=s,
                                model=name,
                                key=key,
                                kind=kind,
                                arm=base[0],
                                obj=base[1],
                                arm_delta=val[0] - base[0],
                                obj_delta=val[1] - base[1],
                                ok=ok,
                                error=err,
                                length=step,
                                guard_cos=cos,
                                direct_cos=float(
                                    torch.nn.functional.cosine_similarity(
                                        grad.flatten(), g.flatten(), 0
                                    )
                                ),
                            )
                        )
        print(case, flush=True)
        pd.DataFrame(rows).to_csv(E / "blocks.csv", index=False)
        pd.DataFrame(updates).to_csv(E / "updates.csv", index=False)
    x = pd.DataFrame(rows).query("case=='scarce' and h==10 and group=='all'")
    y = pd.DataFrame(updates).query("model=='C10' and kind=='direct'")
    g = y.pivot(index="seed", columns="key", values="obj_delta")
    a = interval(x.obj - x.obj_null)
    b = interval(g.selective - g.CPA)
    valid = int(
        y.pivot(index="seed", columns="key", values="ok")[["CPA", "selective"]]
        .all(1)
        .sum()
    )
    out = dict(
        removal=a,
        gain=b,
        feasible=valid,
        launch=a["low"] > 0 and b["low"] > 0 and valid >= 12,
    )
    print(out)
    (E / "gate.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
