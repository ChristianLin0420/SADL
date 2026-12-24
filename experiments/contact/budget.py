"""Same cached line, profiled gradient and guard caps. Compare with a simple projection."""

from .step import *


def run():
    table = (
        pd.read_csv(E / "steps.csv").query("mode=='adam'").set_index(["seed", "method"])
    )
    adam = dict(np.load(E / "adam.npz"))
    rows = []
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
        f, v = [moments(gen(j, 128), 128) for j in [104, 105]]

        def batch(o):
            x, a, y, u = t.data(gen(o, n))
            return T(x), T(u)

        A, B, C, D = map(batch, [185, 186, 187, 188])
        w = T(adam["w_encoder"][i])
        d = T(adam["project"][i])
        b = T(adam["grad_encoder"][i])
        h = T(adam["H_encoder"][i])
        h = (h / h.mean()).clamp_min(0.05)
        dense = table.loc[s, "dense"]
        prog = table.loc[s, "program"]
        d0 = d * dense.scale

        def risk(z, data):
            return float((profiled(z, A, data) + profiled(z, B, data)) / 2)

        start = risk(w + d0, C)
        init = risk(w, D)
        obj = score(w.numpy().T, f, v)[1]
        for kind in ["simple", "spectral"]:
            tic = time.perf_counter()
            tmp = w.clone().requires_grad_()
            g = torch.autograd.grad(
                (profiled(tmp, A, B) + profiled(tmp, B, A)) / 2, tmp
            )[0]
            radius = (h * d.square()).sum().sqrt()
            if kind == "simple":
                err = guard.errors(tmp.T[None])[0]
                grads = [
                    torch.autograd.grad(e, tmp, retain_graph=True)[0] for e in err
                ] + [b]
                bounds = [0.015 - float(e.detach()) for e in err] + [0.0]
            best = d0
            elapsed = np.inf
            cap = int(prog.trial)
            for j in range(cap):
                r = radius / 2**j
                if kind == "simple":
                    z = d0 - r * g / h / (g.square() / h).sum().sqrt()
                    for _ in range(2):
                        for a, lim in zip(grads, bounds):
                            z = z - a / h * ((a * z).sum() - lim).relu() / (
                                a.square() / h
                            ).sum().clamp_min(1e-20)
                    z = z * min(1.0, float(r / (h * z.square()).sum().sqrt()))
                    valid = True
                else:
                    z, valid, _ = program(w, guard, g, b, h, d0, float(r))
                e = float(guard.errors((w + z).T[None]).max())
                if (
                    valid
                    and e <= 0.015
                    and (z * g).sum() < 0
                    and (z * b).sum() <= 1e-12
                    and risk(w + z, C) < start
                ):
                    best = z
                    break
            elapsed = time.perf_counter() - tic
            for metric in ["calls", "clock"]:
                move = d0 if metric == "clock" and elapsed > 0.15 else best
                rows.append(
                    dict(
                        seed=s,
                        method=kind,
                        cap=metric,
                        guard_cap=cap,
                        seconds=elapsed,
                        timeout=metric == "clock" and elapsed > 0.15,
                        guard=float(guard.errors((w + move).T[None]).max()),
                        risk=init - risk(w + move, D),
                        obj=score((w + move).numpy().T, f, v)[1] - obj,
                    )
                )
    pd.DataFrame(rows).to_csv(E / "budget.csv", index=False)


if __name__ == "__main__":
    run()
