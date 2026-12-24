"""Explain the guard comparison after freezing the launch decision."""

from .screen import (
    T,
    obs,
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
    auxiliary,
    augmented,
    E,
    OLD,
    SEEDS,
)
import torch, pandas as pd, numpy as np


def run():
    torch.set_num_threads(1)
    tab = np.load(OLD / "scarce_11200.npz")
    target = np.load(E / "scarce.npz")
    folder = OLD / "models/scarce_11200_dev"
    data = (
        pd.read_csv(E / "updates.csv")
        .query("model=='C10'")
        .set_index(["seed", "method"])
    )
    records = []
    for i, s in enumerate(SEEDS):
        gen = lambda o, n: sample(s, "scarce", tab["radius"][i], o, n)
        x, a = obs(gen(0, 32))
        pre = T(np.load(folder / "prefix.npz")["encoder"][i])
        w = T(np.load(folder / "C10.npz")["encoder"][i]).requires_grad_()
        anchor = select_anchor(
            (x[:, 10:-1] @ pre.T)[None], action_history(a[None], 10), [s]
        )
        guard = CrossFit(
            T(gen(4, 64)["observations"])[None], pre.T[None] @ anchor.selected, 0.015
        )
        f, t = [moments(gen(j, 128), 128) for j in [104, 105]]
        probe = lambda v: score(v.detach().numpy().T, f, t)
        base = probe(w)
        H, X, Y = legs(*obs(gen(103, 64)))
        fits = [fit(*obs(gen(j, 128))) for j in (101, 102)]
        U = T(target["quiet256"][i])

        def moments_at(sl):
            S, N, G = stats(H[sl], X[sl], Y[sl])
            return S - history_product(G, *fits), N

        F, N = moments_at(slice(None))
        for j in range(16):
            b, n = moments_at(slice(472 * j, 472 * (j + 1)))
            eta = 0.05 + 0.225 * (1 + np.cos(np.pi * j / 16))
            eF = b if j == 0 else torch.lerp(eF, b, eta)
            eN = n if j == 0 else torch.lerp(eN, n, eta)
        for name, l in [("base", 0.0), ("new", 0.1)]:
            mat = augmented(F, N, U, l)
            g = torch.autograd.grad(direct(w, mat, N), w)[0]
            alt = torch.autograd.grad(
                auxiliary(w, mat, N, augmented(eF, eN, U, l), eN), w
            )[0]
            z, ok, _, _, _ = project(guard, w, alt, base, probe)
            d = -0.003 * g / g.norm()
            err = guard.errors(w.T[None])[0]
            grads = [torch.autograd.grad(v, w, retain_graph=True)[0] for v in err]
            for _ in range(2):
                for v, a in zip(err.detach(), grads):
                    d = d - a * ((d * a).sum() + v - 0.015).clamp_min(
                        0
                    ) / a.square().sum().clamp_min(1e-16)

            def admissible(length):
                v = w.detach() + length * d / d.norm()
                arms, objs = probe(v)[:2]
                hold = float(guard.errors(v.T[None]).max())
                return (
                    hold <= 0.01500001 and arms >= base[0] - 0.001,
                    hold,
                    arms - base[0],
                    objs - base[1],
                )

            step = data.loc[(s, name)].length
            a, b, c, obj = admissible(step)
            assert a and abs(obj - data.loc[(s, name)].change) < 1e-9
            common = min(data.loc[(s, k)].length for k in ["base", "new"])
            ok2, hold, arm, adv = admissible(common)
            records.append(
                dict(
                    seed=s,
                    method=name,
                    accepted=step,
                    common=common,
                    common_ok=ok2,
                    common_guard=hold,
                    common_arm=arm,
                    common_change=adv,
                    projected=float(d.norm()),
                    halvings=round(np.log2(float(d.norm()) / step)),
                    ema=z[1] - base[1],
                    ema_ok=ok,
                )
            )
    pd.DataFrame(records).to_csv(E / "steps.csv", index=False)


if __name__ == "__main__":
    run()
