"""Capacity pressure in a reduced rank future predictor with measured continuation responses."""

from .screen import T, mark
import torch as t, csv, sys


def run(j, n):
    mark(f"path{j}")
    t.set_default_dtype(t.float64)
    t.set_default_device("cuda")
    rows = []
    for seed in range(j, 20, n):
        t.manual_seed(3100 + seed)
        mix = t.linalg.qr(t.randn(16, 4)).Q

        # arm, object, distractor, delayed dynamics. Two independent fits and evaluation.
        def sample():
            z = t.randn(2048, 4)
            x = z @ mix.T + 0.03 * t.randn(2048, 16)
            return z, x

        z, x = sample()
        v, u = sample()
        actions = t.linspace(-2, 2, 7)

        def values(a):
            # Momentary hit probability is action-independent, completion depends on the context.
            h = 0.1 * a[:, 0].sigmoid()
            target = 0.3 * a[:, 0] + a[:, 1]
            q = t.stack(
                [
                    t.exp(-0.8 * (actions - r[:, None]).square())
                    for r in [
                        target,
                        0.3 * a[:, 0],
                        0.3 * a[:, 0] - a[:, 1],
                        0.3 * a[:, 0] + a[:, 3],
                    ]
                ],
                2,
            )
            return h[:, None, None] + (1 - h[:, None, None]) * q

        Q = values(z)
        Y = values(v)

        def center(q):
            return q - q.mean(1, keepdim=True)

        F = center(Q).flatten(1)
        inc = t.stack([t.ones_like(z[:, 0]), z[:, 0], z[:, 0] ** 2], 1)
        R = F - inc @ t.linalg.lstsq(inc, F).solution
        bank = {
            "ordinary": 0 * R,
            "conditional": R,
            "direct": F,
            "shuffle": R.roll(1, 0),
            "single": R[:, :, None].reshape(2048, 7, 4)[:, :, 0].repeat(1, 4),
        }
        xtx = x.T @ x + 1.0e-5 * t.eye(16)
        w = t.linalg.inv(t.linalg.cholesky(xtx))
        for mode, sup in bank.items():
            cov = t.zeros(16, 16)
            for step in range(61):
                gains = [1.6, 1.2, 0.2, 0.2] if step < 16 else [1.6, 0.3, 0.75, 0.2]
                m = (
                    w
                    @ x.T
                    @ t.cat(
                        [z * t.tensor(gains), sup * (1.2 if step >= 36 else 0.0)], 1
                    )
                )
                cov = 0.8 * cov + 0.2 * m @ m.T
                if step % 5:
                    continue
                basis = w.T @ t.linalg.eigh(cov).eigenvectors[:, -2:]
                train = x @ basis
                test = u @ basis
                dec = t.linalg.lstsq(train, z).solution
                est = test @ dec
                r2 = 1 - (est - v).square().sum(0) / ((v - v.mean(0)) ** 2).sum(0)

                # Independently fit a quadratic readout with the same budget for all five methods.
                def features(tensor):
                    a, b = tensor.T
                    return t.stack([t.ones_like(a), a, b, a * b, a * a, b * b], 1)

                s = (
                    features(test)
                    @ t.linalg.lstsq(features(train), Q[:, :, 0]).solution
                )
                val = Y[:, :, 0].gather(1, s.argmax(1, keepdim=True)).mean()
                rows.append(
                    [
                        seed,
                        mode,
                        step,
                        *r2.tolist(),
                        val.item(),
                        Y[:, :, 0].amax(1).mean().item(),
                    ]
                )
    with (T / f"path{j}.csv").open("w") as f:
        o = csv.writer(f, lineterminator="\n")
        o.writerow("seed method step arm object nuisance fourth value oracle".split())
        o.writerows(rows)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
