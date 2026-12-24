"""Correct ranking supervision on menus without a winner or without a loser."""

from .localize import *

arms = methods[2:] + [k for k in extra if k.endswith("_cap")]


def check():
    x = torch.tensor(
        [[-8.0, 6.0], [1.0, 2.0], [-5.0, 9.0], [4.0, -5.0]],
        device="cuda",
        requires_grad=True,
    )
    y = torch.tensor([[0, 0], [1, 1], [1, 0], [1, 0]], device="cuda")
    l = ranking(x, y)
    g = torch.autograd.grad(l, x)[0]
    assert (
        g[:2].abs().max() == 0 and g[2, 0] < 0 and g[2, 1] > 0 and g[3].abs().max() == 0
    )
    assert abs(l.item() - (14 + M) ** 2 / 4) < 1e-4


def run(j, n):
    mark(f"correct{j}")
    check()
    d = blockdata()
    c = crossdata(d)
    last = -1
    for q in range(j, 3 * len(arms), n):
        key = arms[q // 3]
        seed = q % 3
        tag = f"{seed}_{key}"
        if seed != last:
            folds = prepare(seed, d, c)
            last = seed
        v, cv, net = folds[-1]
        p = v["pred"]
        trace = [] if key in ["paired", "unpaired"] else None
        t = time.time()
        if key.endswith("_cap"):
            m, _ = train(folds, key, seed + 3072)
        else:
            m = fit(folds, key, seed + 3072, trace)
        with torch.no_grad():
            s, u = apply(m, key, v, net)
            cs, cu = apply(m, key, cv, net)
            raw = m(v, p)
            w = m(cv, cv["pred"])
            if key == "score":
                fixed = (
                    score(net, cv, cv["pred"]) + w[:, :, -1] - avg(raw[:, :, -1])[256:]
                )
                dup = s
            else:
                a = raw[:, :, :192]
                fixed = score(net, cv, cv["pred"] + w[:, :, :192] - avg(a)[256:])
                dup = score(net, v, p + a - avg(torch.cat([a, a[:, 1:3]], 1)))
            er = contrast(p + u - v["t"])[256:]
            ce = contrast(cv["pred"] + cu - cv["t"])
            target = torch.tensor(
                np.load(T / f"out/heads{seed}.npz")["target"], device="cuda"
            )
            align = torch.stack(
                [
                    norm(target) ** 2,
                    norm(u) ** 2,
                    (target * u).sum((1, 2)),
                    norm(u - target) ** 2,
                ],
                1,
            )
            assert torch.isfinite(s).all() and avg(u).abs().max() < 1e-5
            save(
                T / f"out/correct{tag}.npz",
                s=s,
                y=v["y"],
                error=(p + u - v["t"]).square().mean((1, 2)),
                effect=(er - swap(ce)).square().mean((1, 2)),
                audit=audit(m, key, folds),
                fixed=fixed,
                duplicate=dup,
                align=align,
                trace=torch.stack(trace) if trace else np.zeros((0, 6)),
                elapsed=time.time() - t,
            )
            torch.save(m.state_dict(), T / f"out/correct{tag}.pt")
            print(q, key, seed)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
