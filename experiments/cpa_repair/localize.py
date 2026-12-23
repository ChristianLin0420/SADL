"""Post hoc matched objective ablation and a training-versus-validation audit."""

from .students import *

extra = [
    "distill_off",
    "unpaired_off",
    "paired_off",
    "distill_cap",
    "unpaired_cap",
    "paired_cap",
    "sham_off",
]


def train(folds, arm, seed, legacy=False):
    key, mode = arm.split("_")
    torch.manual_seed(seed)
    m = Student().cuda()
    o = opt(m)
    diagnostic = []
    for step in range(512):
        v, c, net = folds[step % 5]
        N = len(v["y"]) // 3
        r = torch.randint(N, (64,), device="cuda")
        pair = torch.stack([r[32:] * 2, r[32:] * 2 + 1], 1).flatten()
        d = subset(v, torch.cat([r[:32], pair + N]))
        s, u = apply(m, key, d, net)
        err = d["pred"] + u - d["t"]
        target = d["target"] * (-1 if key == "sham" else 1)
        loss = (target - u).square().mean() + 0.25 * err.square().mean()
        if key in ["paired", "unpaired"]:
            cr = subset(c, pair)
            _, cu = apply(m, key, cr, net)
            e = contrast(cr["pred"] + cu - cr["t"])
            a = contrast(err[32:])
            extra = (
                0.5 * (a - swap(e)).square().mean()
                if key == "paired"
                else 0.5 * (a.square().mean() + e.square().mean())
            )
            loss = loss + 0.25 * extra
        if mode == "cap" or step % 32 == 0:
            hinge = 10 * ranking(s, d["y"], legacy)
            grad = torch.autograd.grad(loss, u, retain_graph=True)[0]
            h = torch.autograd.grad(hinge, u, retain_graph=True)[0]
            scale = (0.5 * norm(grad) / norm(h).clamp_min(1.0e-12)).clamp_max(1)
            if mode == "cap":
                loss = loss + (h * scale[:, None, None] * u).sum()
            if step % 32 == 0:
                diagnostic.append(
                    torch.stack([norm(grad).mean(), norm(h).mean(), scale.mean()])
                )
        update(m, o, loss)
    return m.eval(), torch.stack(diagnostic)


@torch.no_grad()
def audit(m, key, folds):
    out = []
    for f, (v, c, net) in enumerate(folds):
        s, u = apply(m, key, v, net)
        p = v["pred"]
        err = norm(p + u - v["t"]) ** 2 - norm(p - v["t"]) ** 2
        y = v["y"]
        base = score(net, v, p)
        out.append(
            torch.stack(
                [
                    win(base, y),
                    win(s, y),
                    err,
                    norm(u),
                    margin(s, y),
                    y.min(1).values,
                    y.max(1).values,
                ],
                1,
            )
        )
    return torch.cat(out)


def run(j, n):
    mark(f"localize{j}")
    d = blockdata()
    c = crossdata(d)
    last = -1
    for q in range(j, 21, n):
        arm = extra[q // 3]
        key = arm.split("_")[0]
        seed = q % 3
        if seed != last:
            folds = prepare(seed, d, c)
            last = seed
        m, diag = train(folds, arm, 3072 + seed, legacy=True)
        v, cv, net = folds[-1]
        with torch.no_grad():
            s, u = apply(m, key, v, net)
            cs, cu = apply(m, key, cv, net)
            a = contrast(v["pred"] + u - v["t"])[256:]
            b = contrast(cv["pred"] + cu - cv["t"])
            save(
                T / f"out/extra{seed}_{arm}.npz",
                s=s,
                diag=diag,
                y=v["y"],
                u=norm(u),
                error=(v["pred"] + u - v["t"]).square().mean((1, 2)),
                effect=(a - swap(b)).square().mean((1, 2)),
                audit=audit(m, key, folds),
            )
            torch.save(m.state_dict(), T / f"out/ablate{seed}_{arm}.pt")
            if q < 3:
                records = {}
                for item in methods:
                    m.load_state_dict(
                        torch.load(
                            T / f"out/student{seed}_{item}.pt", weights_only=True
                        )
                    )
                    records[item] = audit(m, item, folds)
                save(T / f"out/fit{seed}.npz", **records)
        print(q, arm)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
