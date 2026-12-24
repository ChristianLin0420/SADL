from experiments.joint.geometry import SEEDS, setup, T, PRE, guards, torch, np, pd
from .common import E
from experiments.contact.step import direct, moments, score, projected
from mh_peira_svreg.budget import profile_gain
from mh_peira_svreg.joint import level, guarded_step
import time


def run(alignment="budget"):
    prefix = "" if alignment == "budget" else alignment + "_"
    torch.set_num_threads(1)
    adam = dict(np.load(PRE / "adam.npz"))
    geometry = dict(np.load(E / "moments.npz"))
    rows, control, attempts = [], [], []
    for i, s in enumerate(SEEDS):
        gen, t, n, _ = setup(i)
        guard, _, _ = guards(i, gen)
        held = T(gen(312, 64)["observations"])[None]
        fit, audit = [moments(gen(o, 128), 128) for o in (310, 311)]

        def batch(o):
            x, a, r, j = t.data(gen(o, 128))
            return T(x), T(x @ t.U), T(a), T(r)

        A, B, C, D = [batch(o) for o in (306, 307, 308, 309)]

        def loss(w, f, q):
            return torch.stack(
                [
                    level(w, f[:2], q[:2]),
                    profile_gain(w, (f[0], *f[2:]), (q[0], *q[2:])),
                ]
            )

        def risk(w, q):
            return ((loss(w, A, q) + loss(w, B, q)) / 2).numpy()

        w = T(adam["w_encoder"][i]).requires_grad_()
        d = T(adam["project"][i])
        h = T(adam["H_encoder"][i])
        h = (h / h.mean()).clamp_min(0.05)
        radius = float((h * d.square()).sum().sqrt())
        g = []
        for y in (loss(w, A, B) + loss(w, B, A)) / 2:
            g.append(torch.autograd.grad(y, w, retain_graph=True)[0])
        scale = np.array([float((a.square() / h).sum().sqrt()) * radius for a in g])
        grad = [a / b for a, b in zip(g, scale)]
        ref = score(w.detach().numpy().T, fit, audit)
        probe = lambda z: np.array(score(z.detach().numpy().T, fit, audit)) - ref
        N = T(geometry["noise"][i])
        align = {}
        for key in geometry:
            if key == "noise":
                continue
            F = T(geometry[key][i])
            fn = lambda x: direct(x, F, N)
            a = torch.autograd.grad(fn(w), w)[0]
            align[key] = a
            delta = projected(w, a, guard)
            for k in range(13):
                z = w.detach() + delta * 2**-k
                if guard.errors(z.T[None]).max() <= 0.015:
                    break
            else:
                z = w.detach()
            # Direct differentiable solve and finite directional curvature on the same trial axis.
            v = delta / delta.norm()
            _, hv = torch.autograd.functional.hvp(fn, w, v)
            eps = 1e-4
            fd = (fn(w + eps * v) + fn(w - eps * v) - 2 * fn(w)) / eps**2
            control.append(
                dict(
                    seed=s,
                    method=key,
                    arm=probe(z)[0],
                    obj=probe(z)[1],
                    length=float((z - w.detach()).norm()),
                    curvature=float((v * hv).sum()),
                    finite=fd.item(),
                    norm=a.norm().item(),
                )
            )
        b = T(adam["grad_encoder"][i]) + 0.1 * (align[alignment] - align["ordinary"])
        w = w.detach()
        zero = torch.zeros_like(w)
        valid = risk(w, C)
        orig = risk(w, D)

        def err(u):
            return guard.errors((w + u).T[None]).max().item()

        def accept(u):
            return (valid - risk(w + u, C)) / scale

        def record(label, u, chosen=True, sec=0, trials=0):
            z = w + u
            delta = probe(z)
            val = orig - risk(z, D)
            heldout = max(float(j(z.T[None], held)[1]) for j in guard.folds)
            rows.append(
                dict(
                    seed=s,
                    method=label,
                    chosen=chosen,
                    arm=delta[0],
                    obj=delta[1],
                    state=val[0],
                    effect=val[1],
                    guard=err(u),
                    external=heldout,
                    length=float(u.norm()),
                    cos=float((grad[0] * grad[1] / h).sum() * radius**2),
                    base=float((u * b).sum()),
                    seconds=sec,
                    trials=trials,
                )
            )

        record("zero", zero)
        record("historical", d)
        tic = time.perf_counter()
        d0, progress = zero, np.zeros(2)
        for alpha in np.arange(64, 0, -1) / 64:
            u = alpha * d
            if err(u) <= 0.015 and (b * u).sum() <= 0:
                actual = accept(u)
                if actual.min() > progress.min():
                    d0, progress = u, actual
        record("dense", d0, sec=time.perf_counter() - tic, trials=64)
        moves = []
        for key in ["simple", "program"]:
            tic = time.perf_counter()
            best = d0
            selected = False
            for j in range(3):
                u, ok, pred, it = guarded_step(
                    w, guard, grad, b, h, d0, radius / 2**j, key == "simple"
                )
                actual = accept(u) - progress
                safe = err(u)
                selected = bool(
                    ok
                    and pred > 0
                    and safe <= 0.015
                    and (b * u).sum() <= 1e-12
                    and actual.min() > 0
                )
                attempts.append(
                    dict(
                        seed=s,
                        method=key,
                        trial=j + 1,
                        solver=ok,
                        pred=pred,
                        state=actual[0],
                        effect=actual[1],
                        guard=safe,
                        selected=selected,
                        iterations=it,
                    )
                )
                if selected:
                    best = u
                    break
            record(key, best, selected, time.perf_counter() - tic, j + 1)
            moves.append(best)
        length = min(z.norm() for z in moves)
        for _ in range(16):
            pair = [length * z / z.norm().clamp_min(1e-15) for z in moves]
            if all(err(z) <= 0.015 for z in pair):
                break
            length /= 2
        else:
            pair = [zero, zero]
        for k, z in zip(["matched_simple", "matched_program"], pair):
            record(k, z)
        print(s, selected, flush=True)
        for k, tab in [("steps", rows), ("alignment", control), ("trials", attempts)]:
            pd.DataFrame(tab).to_csv(E / (prefix + k + ".csv"), index=False)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--alignment", choices=["budget", "ordinary", "none"], default="budget"
    )
    run(p.parse_args().alignment)
