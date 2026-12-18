from .identify import E, OLD, SEEDS
from experiments.selective.screen import (
    T,
    obs,
    interval,
    stats,
    project,
    select_anchor,
    action_history,
    CrossFit,
    moments,
    score,
    sample,
    legs,
    fit,
    history_product,
    direct,
    moment,
    auxiliary,
)
from mh_peira_svreg.isolation import augmented
import numpy as np, pandas as pd, json, torch


def identify():
    df = pd.read_csv(E / "scarce.csv").query("n==256")
    q, f = [
        df[df.method == name].set_index("seed").loc[list(SEEDS)]
        for name in ["quiet", "full"]
    ]
    a = interval(f.arm - q.arm)
    o = interval(q.obj - f.obj)
    ratio = float(q.ratio.mean())
    count = int(q.active.sum())
    return dict(
        detections=count,
        reduced_arm=a,
        object=o,
        ratio=ratio,
        passed=bool(count >= 12 and a["low"] > 0 and o["low"] > -0.05 and ratio <= 0.1),
    )


def run():
    torch.set_num_threads(1)
    test = identify()
    print(test, flush=True)
    tab = np.load(OLD / "scarce_11200.npz")
    target = np.load(E / "scarce.npz")
    folder = OLD / "models/scarce_11200_dev"
    W = {m: np.load(folder / (m + ".npz"))["encoder"] for m in ("C10", "H10", "prefix")}
    out = []
    for i, s in enumerate(SEEDS):
        gen = lambda o, n: sample(s, "scarce", tab["radius"][i], o, n)
        x, a = obs(gen(0, 32))
        w = T(W["prefix"][i])
        anchor = select_anchor(
            (x[:, 10:-1] @ w.T)[None], action_history(a[None], 10), [s]
        )
        guard = CrossFit(
            T(gen(4, 64)["observations"])[None], w.T[None] @ anchor.selected, 0.015
        )
        f, t = [moments(gen(j, 128), 128) for j in [104, 105]]

        def probe(w):
            return score(w.detach().numpy().T, f, t)

        data = gen(103, 64)
        H, X, Y = legs(*obs(data))
        S, N, G = stats(H, X, Y)
        fits = [fit(*obs(gen(j, 128))) for j in (101, 102)]
        M = history_product(G, *fits)
        U = T(target["quiet256"][i])
        active = target["quieton256"][i]
        for m in W:
            w = T(W[m][i]).requires_grad_()
            base = probe(w)
            F = S if m == "H10" else S - M
            control = augmented(F, N, U, 0.1 if active else 0)
            mats = dict(
                base=F,
                new=control,
                random=augmented(F, N, T(target["random256"][i])),
                shift=augmented(F, N, T(target["shifted256"][i])),
                old=augmented(F, N, T(target["full256"][i])),
                oracle=augmented(F, N, T(data["mixing"][:, 2:4])),
                selective=moment(S, M, U),
            )
            dirs = {}
            for name, mat in mats.items():
                grad = torch.autograd.grad(direct(w, mat, N), w)[0]
                dirs[name] = -grad / grad.norm()
                val, ok, err, step, cos = project(guard, w, grad, base, probe)
                out.append(
                    dict(
                        seed=s,
                        model=m,
                        method=name,
                        arm=base[0],
                        obj=base[1],
                        arm_change=val[0] - base[0],
                        change=val[1] - base[1],
                        feasible=ok,
                        error=err,
                        length=step,
                        cos=cos,
                    )
                )
            # Retain the same length and exact feasibility for the two unprojected directions.
            for j in range(17):
                length = 0.003 * 2 ** (-j)
                pair = [w.detach() + length * dirs[l] for l in ("base", "new")]
                z = [probe(v) for v in pair]
                if all(
                    float(guard.errors(v.T[None]).max()) <= 0.01500001
                    and a[0] >= base[0] - 0.001
                    for v, a in zip(pair, z)
                ):
                    break
            else:
                length = 0
                z = [base, base]
            for key, val in zip(("base_equal", "new_equal"), z):
                out.append(
                    dict(
                        seed=s,
                        model=m,
                        method=key,
                        arm=base[0],
                        obj=base[1],
                        arm_change=val[0] - base[0],
                        change=val[1] - base[1],
                        feasible=length > 0,
                        length=length,
                    )
                )
    d = pd.DataFrame(out)
    d.to_csv(E / "updates.csv", index=False)
    g = d[d.model == "C10"].pivot(index="seed", columns="method", values="change")
    a = interval(g.new - g.base)
    feasible = int(
        d[d.model == "C10"]
        .pivot(index="seed", columns="method", values="feasible")[["base", "new"]]
        .all(axis=1)
        .sum()
    )
    decision = dict(
        identification=test,
        extra=a,
        feasible=feasible,
        train=bool(test["passed"] and a["low"] > 0 and feasible >= 12),
    )
    print(decision)
    (E / "gate.json").write_text(json.dumps(decision, indent=2) + "\n")


if __name__ == "__main__":
    run()
