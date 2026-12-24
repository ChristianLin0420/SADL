"""Separate early head and conditional continuation head, measure residual transfer."""

from .students import *
from .localize import extra
import itertools


def run(j, n):
    mark(f"heads{j}")
    d = blockdata()
    for q in range(j, 6, n):
        seed = q % 3
        i = 6 * seed + 5 + 18 * (q // 3)
        test = subset(d, split(5)[1])
        idx = torch.arange(len(test["y"]), device="cuda")
        models = [restore(T / f"out/f{i:02}_{b}.pt", test) for b in (0, 1)]
        ps = [m(test, idx) for m, net in models]
        out = {}
        for a, b, c, e in itertools.product(range(2), repeat=4):
            p = avg(ps[a]) + contrast(ps[b]) if a != b else ps[a]
            late = models[c][1](inputs({**test, "p": p}, "base")).sigmoid()[:, :, 0]
            early = models[e][1](inputs({**test, "p": p}, "base")).sigmoid()[:, :, 1]
            out[f"s{a}{b}{c}{e}"] = early + (1 - early) * late
        if q < 3:
            v = models[0][1]
            teach = expand(v, test, ps[0])
            target = teach["u"]
            test["pred"] = ps[0]
            out["target"] = target
            for key in methods + extra:
                f = "student" if key in methods else "ablate"
                student = Student().cuda()
                student.load_state_dict(
                    torch.load(T / f"out/{f}{seed}_{key}.pt", weights_only=True)
                )
                student.eval().requires_grad_(False)
                _, u = apply(student, key.split("_")[0], test, v)
                out[key] = torch.stack(
                    [
                        norm(target) ** 2,
                        norm(u) ** 2,
                        (target * u).sum((1, 2)),
                        norm(u - target) ** 2,
                    ],
                    1,
                )
            for fold in range(5):
                data = subset(d, split(fold)[1])
                ix = torch.arange(len(data["y"]), device="cuda")
                m, h = restore(T / f"out/f{6*seed+fold:02}_0.pt", data)
                base = m(data, ix)
                full = models[0][0](data, ix)
                out[f"gap{fold}"] = torch.stack(
                    [
                        (base - full).square().mean((1, 2)),
                        (base - data["t"]).square().mean((1, 2)),
                        (full - data["t"]).square().mean((1, 2)),
                        win(score(h, data, base), data["y"]),
                        win(score(v, data, full), data["y"]),
                    ],
                    1,
                )
        save(T / f"out/heads{q}.npz", **out)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
