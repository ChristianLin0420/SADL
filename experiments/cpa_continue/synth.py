"""Finite delayed decision process. Exact population values and finite sampled branch feedback."""

from .screen import mark, T
import torch as t, sys, csv, itertools

cases = [
    "visible",
    "irrelevant",
    "shared",
    "duplicate",
    "missing",
    "early",
    "hidden",
    "history",
    "stochastic",
    "delayed",
]


def span(x):
    return x.amax(-1) - x.amin(-1)


def ctr(x):
    return x - x.mean(-1, keepdim=True)


def run(j, n):
    mark(f"synth{j}")
    t.set_default_device("cuda")
    t.set_default_dtype(t.float64)
    rows = []
    for cid, case in enumerate(cases):
        for k, w in itertools.product([5, 11], [1, 3]):
            # 20 independent tasks, each with 8 incumbent contexts x 4 equally likely variations
            if (4 * cid + 2 * (k == 11) + (w == 3)) % n != j:
                continue
            t.manual_seed(cid * 100 + k)
            shape = (20, 8, 1, k)
            base = 0.12 * t.randn(*shape)
            z = t.tensor(
                [
                    [-1.0, -1.0, 1.0],
                    [-1.0, 1.0, -1.0],
                    [1.0, -1.0, -1.0],
                    [1.0, 1.0, 1.0],
                ]
            )
            modes = 0.28 * t.randn(20, 8, 3, k)
            weights = t.tensor(
                [[1.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.7, 0.7, 0.0]]
            )
            if case == "duplicate":
                weights[1:4] = weights[0]
            if case == "missing":
                weights[-1] = t.tensor([0.0, 0.0, 1.0])
                weights[3] = weights[1]
            diff = t.einsum("scdk,fd,jd->scfjk", modes, z, weights)
            b = base.unsqueeze(3)
            if case == "irrelevant":
                diff.zero_()
            if case == "shared":
                b[..., 0] = 4
            q = (0.5 + b + diff).clamp(0, 1)
            if case == "early":
                q = (0.5 + b + diff[:, :, :, :1]).clamp(0, 1).expand_as(q)
            if case == "hidden":
                q = q.mean(2, keepdim=True).expand_as(q)
            if case == "stochastic":
                q = 0.15 + 0.7 * q
            # First hit shared across all continuations. Remaining success depends on the second decision.
            early = (
                (0.25 + 0.1 * b).clamp(0, 1)
                if case not in ("delayed", "history", "hidden", "early")
                else t.zeros_like(b)
            )
            if case == "early":
                early = q
            late = t.zeros_like(q) if case == "early" else q
            q = early + (1 - early) * late

            # An observable contrast basis. w=1 restricts the fitted representation.
            def cond(x):
                return x - x.mean(2, keepdim=True)

            def proj(x):
                return t.einsum("scfjk,fd,gd->scgjk", x, z[:, :w], z[:, :w]) / 4

            y = ctr(q)
            train = ctr(t.binomial(t.full_like(q, 32), q) / 32)
            val = ctr(t.binomial(t.full_like(q, 32), q) / 32)
            d = cond(y)
            pred = proj(cond(train))
            target = q[:, :, :, -1]
            coarse = target.mean(2, keepdim=True)
            fine = target.max(-1).values.mean((1, 2))
            low = coarse.max(-1).values.mean((1, 2))
            info = fine - low

            def value(s):
                return target.gather(-1, s.argmax(-1, keepdim=True)).mean((1, 2, 3))

            bv = train[:, :, :, -1].mean(2, keepdim=True)
            beta = span(bv - ctr(coarse)).mean((1, 2))
            for rule, ix in [
                ("duplicate", [0, 1]),
                ("diverse", [0, 2]),
                ("all", [0, 1, 2, 3]),
            ]:
                # Calibration weights from independent noisy measurements.
                x = cond(val)[:, :, :, ix].transpose(-1, -2).flatten(1, 3)
                v = cond(val)[:, :, :, -1].flatten(1)
                a = t.linalg.pinv(x) @ v[:, :, None]

                def combine(u):
                    return t.einsum("scfjk,sjl->scfk", u[:, :, :, ix], a)

                rho = span(d[:, :, :, -1] - combine(d)).mean((1, 2))
                eps = span(d[:, :, :, ix] - pred[:, :, :, ix]).mean((1, 2)).amax(1)
                kap = a.abs().sum((1, 2))
                achieved = value(bv + combine(pred))
                bound = beta + kap * eps + rho
                assert (fine - achieved <= bound + 1e-10).all()
                assert (info >= -1e-12).all()
                if case in ("hidden", "irrelevant", "shared"):
                    assert info.abs().max() < 1e-10
                direct = value(bv + pred[:, :, :, -1])
                assert t.allclose(value(bv + combine(pred)), achieved)
                perm = t.randperm(k)
                s = bv + combine(pred)
                assert t.allclose(s[..., perm].amax(-1), s.amax(-1))
                # Resolve ties by stable physical action ID
                chosen = t.where(
                    s[..., perm] == s.amax(-1, keepdim=True), perm, k
                ).amin(-1)
                assert t.equal(chosen, s.argmax(-1))
                values = t.stack(
                    [
                        fine,
                        low,
                        info,
                        achieved,
                        direct,
                        beta,
                        eps,
                        rho,
                        kap,
                        bound,
                        fine - achieved,
                    ],
                    1,
                )
                for seed, item in enumerate(values.tolist()):
                    rows.append([case, k, w, seed, rule, *item])
    with (T / f"synth{j}.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "case actions width seed library full coarse info value direct beta eps rho kappa budget regret".split()
        )
        out.writerows(rows)
    print(len(rows))


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
