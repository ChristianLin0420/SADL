"""Counterfactual one-step transactions. No in-place updates of archive state."""

from .target import setup, ISO, SEEDS, folder, E, interval
from experiments.isolation.screen import (
    T,
    obs,
    stats,
    select_anchor,
    action_history,
    CrossFit,
    moments,
    score,
    legs,
    fit,
    history_product,
    direct,
    augmented,
)
from experiments.response.eval import predict
from mh_peira_svreg.contact_response import profiled
from mh_peira_svreg.guard_step import program
import numpy as np, torch, pandas as pd, json, time


def projected(w, g, guard):
    d = -0.003 * g / g.norm()
    err = guard.errors(w.T[None])[0]
    grad = [torch.autograd.grad(e, w, retain_graph=True)[0] for e in err]
    for _ in range(2):
        for e, a in zip(err.detach(), grad):
            d = d - a * ((a * d).sum() + e - 0.015).clamp_min(
                0
            ) / a.square().sum().clamp_min(1e-16)
    return d.detach()


def run():
    torch.set_num_threads(1)
    ok = json.loads((E / "target.json").read_text())["passed"]
    adam = dict(np.load(E / "adam.npz"))
    rows, trace = [], []
    for i, s in enumerate(SEEDS):
        gen, t, n, _ = setup(i)
        pre = T(np.load(folder / "prefix.npz")["encoder"][i])
        x, a = obs(gen(0, 32))
        anchor = select_anchor(
            (x[:, 10:-1] @ pre.T)[None], action_history(a[None], 10), [s]
        )
        guard = CrossFit(
            T(gen(4, 64)["observations"])[None], pre.T[None] @ anchor.selected, 0.015
        )
        held = T(gen(189, 64)["observations"])[None]
        f, v = [moments(gen(j, 128), 128) for j in [104, 105]]
        S, N, G = stats(*legs(*obs(gen(103, 64))))
        F = S - history_product(G, *[fit(*obs(gen(j, 128))) for j in (101, 102)])

        def batch(o):
            x, a, y, u = t.data(gen(o, n))
            return T(x), T(u)

        A, B, C, D = map(batch, [185, 186, 187, 188])

        def risk(w, split):
            return (profiled(w, A, split) + profiled(w, B, split)) / 2

        def probe(w):
            return score(w.detach().numpy().T, f, v)

        check = gen(190, 32)
        X = check["observations"].astype(float)
        act = check["actions"]
        params = {
            k[2:]: z[i].astype(float)
            for k, z in adam.items()
            if k.startswith("w_") and k not in ("w_encoder", "w_cost")
        }

        def prediction(w, scale):
            p = {k: z + scale * adam["move_" + k][i] for k, z in params.items()}
            code = X @ w.detach().numpy().T
            return np.mean((predict(p, code[:, :-1], act) - code[:, 1:]) ** 2)

        h = T(adam["H_encoder"][i])
        h = (h / h.mean()).clamp_min(0.05)
        for mode in ("adam", "normalized"):
            old = T(np.load(folder / "C10.npz")["encoder"][i])
            w = (
                T(adam["w_encoder"][i]) if mode == "adam" else old.clone()
            ).requires_grad_()
            base = probe(w)
            b = (
                T(adam["grad_encoder"][i])
                if mode == "adam"
                else torch.autograd.grad(direct(w, F, N), w)[0]
            )
            d = T(adam["project"][i]) if mode == "adam" else projected(w, b, guard)
            extra = projected(
                w,
                torch.autograd.grad(direct(w, augmented(F, N, T(t.U), 0.1), N), w)[0],
                guard,
            )
            w = w.detach()

            def error(z):
                return float(guard.errors((w + z).T[None]).max())

            def accept(z):
                return float(risk(w + z, C))

            zero = torch.zeros_like(w)
            start = accept(zero)
            orig = float(risk(w, D))

            def record(label, z, calls, elapsed, scale=0, chosen=True, **kw):
                q = w + z
                arm, obj, _ = probe(q)
                pred = prediction(q, scale) if mode == "adam" else None
                rows.append(
                    dict(
                        seed=s,
                        mode=mode,
                        method=label,
                        guard=error(z),
                        independent=max(
                            float(j(q.T[None], held)[1]) for j in guard.folds
                        ),
                        length=float(z.norm()),
                        arm=arm - base[0],
                        obj=obj - base[1],
                        risk=orig - float(risk(q, D)),
                        accept=start - accept(z),
                        calls=calls,
                        seconds=elapsed,
                        scale=scale,
                        pred=pred,
                        chosen=chosen,
                        base=float((b * z).sum()),
                        **kw
                    )
                )

            record("zero", zero, 0, 0)
            # Halving for historical and original augmented directions.
            for name, direction in [("half", d), ("augmented", extra)]:
                tic = time.perf_counter()
                for j in range(13):
                    scale = 2.0 ** (-j)
                    move = direction * scale
                    if error(move) <= 0.015 and (
                        mode == "adam" or probe(w + move)[0] >= base[0] - 0.001
                    ):
                        break
                else:
                    scale, move = 0, zero
                elapsed = time.perf_counter() - tic
                record(name, move, j + 1, elapsed, scale)
                if name == "half" and mode == "adam":
                    assert float((old - w - move).abs().max()) < 1e-6
                    record("independent", move, j + 1, elapsed, 1.0)
            # Compare nested compute caps. Only observable acceptance selects d0.
            tic = time.perf_counter()
            d0, ref, at = zero, start, 0.0
            hist = []
            for j, alpha in enumerate(
                sorted(
                    set(
                        [2.0 ** (-k) for k in range(13)]
                        + [k / 64 for k in range(1, 65)]
                    ),
                    reverse=True,
                ),
                1,
            ):
                z = alpha * d
                err = error(z)
                test = (
                    accept(z) if err <= 0.015 and float((z * b).sum()) <= 0 else np.nan
                )
                if test < ref:
                    d0, ref, at = z, test, alpha
                sec = time.perf_counter() - tic
                trace.append(
                    dict(
                        seed=s,
                        mode=mode,
                        alpha=alpha,
                        guard=err,
                        accept=start - test,
                        best=start - ref,
                        seconds=sec,
                        calls=j,
                    )
                )
                hist.append((sec, d0, at))
            record("dense", d0, j, sec, at)
            record("separate", d0, j, sec, 1.0)
            if not ok:
                continue
            tic = time.perf_counter()
            tmp = w.requires_grad_()
            g = torch.autograd.grad(
                (profiled(tmp, A, B) + profiled(tmp, B, A)) / 2, tmp
            )[0]
            w = w.detach()
            rad = float((h * d.square()).sum().sqrt())
            chosen = False
            count = 0
            for k in range(3):
                u, converged, it = program(w, guard, g, b, h, d0, rad / 2**k)
                count += it
                if (
                    converged
                    and (u * g).sum() < 0
                    and (u * b).sum() <= 1e-12
                    and error(u) <= 0.015
                    and accept(u) < ref
                ):
                    chosen = True
                    break
            elapsed = time.perf_counter() - tic
            z = u if chosen else d0
            record(
                "program",
                z,
                j + k + 1,
                sec + elapsed,
                1.0,
                chosen,
                iterations=count,
                trial=k + 1,
                predicted=-float((g * z).sum()),
                extra_time=elapsed,
            )
            # Compare pure directions at a common nonzero verified distance.
            common = min(float(z.norm()), float(d.norm()))
            for _ in range(16):
                zz = [p * common / p.norm().clamp_min(1e-20) for p in (d, z)]
                if all(error(m) <= 0.015 for m in zz):
                    break
                common /= 2
            else:
                zz = [zero, zero]
            for label, m in zip(("equal_base", "equal_program"), zz):
                record(label, m, 0, 0)
        print(s, flush=True)
        pd.DataFrame(rows).to_csv(E / "steps.csv", index=False)
        pd.DataFrame(trace).to_csv(E / "lines.csv", index=False)


if __name__ == "__main__":
    run()
