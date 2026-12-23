"""Simultaneous predictor learning on fresh stochastic batches, k=1,2,3."""

from .cache import T
import torch, csv


def run():
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(9511)
    rows = []
    for k in (1, 2, 3):
        # k=2 keeps arm and rotates a distractor into object. k=3 has all factors.
        axis = k - 1 if k < 3 else 0
        frames = torch.eye(3)[:, [0, 2, 1]][:, :k]
        p = torch.tensor([0.0, 0.01, 0.2, 0.5, 0.8, 0.99]).repeat_interleave(20)
        seq = p.repeat(3)
        theta0 = seq.sqrt().asin()
        u = frames.expand(len(seq), -1, -1).clone()
        if k < 3:
            u[:, :, axis] = (
                theta0.cos()[:, None] * frames[:, axis]
                + theta0.sin()[:, None] * torch.eye(3)[:, 1]
            )
        # fit an actual bilinear predictor with joint gradients, compare to exposed score
        w = torch.zeros(len(u), 2, k, k)

        def trial():
            x = torch.randn(20, 256, 3)
            a = 2 * torch.randint(2, (20, 256)) - 1.0
            c = torch.stack([a * 0 + 0.6, a * 0.8, a * 0 + 0.2], -1)
            y = x * c + torch.randn_like(x) * (1 - c**2).sqrt()
            return x.repeat(18, 1, 1), y.repeat(18, 1, 1), a.repeat(18, 1)

        for step in range(401):
            if step in (0, 100, 400):
                for j, (arm, obj) in enumerate(u.square().sum(2)[:, :2].tolist()):
                    rows.append(
                        [
                            k,
                            ["J", "S", "H1"][j // 120],
                            j % 20,
                            float(seq[j]),
                            step,
                            arm,
                            obj,
                        ]
                    )
            if step == 400:
                break
            x, y, a = trial()
            u.requires_grad_()
            w.requires_grad_()
            z = x @ u
            t = y @ u
            pred = z @ w[:, 0] + (z @ w[:, 1]) * a[:, :, None]
            regression = (2 * pred * t - pred.square()).sum((1, 2)) / 256

            # split moments over independent roots
            def moment(s, h):
                def half(p, q, b):
                    return torch.stack([p.mT @ q, (p * b[..., None]).mT @ q], 1) / 128

                return (
                    half(s[:, :128], h[:, :128], a[:, :128])
                    * half(s[:, 128:], h[:, 128:], a[:, 128:])
                ).sum((1, 2, 3))

            score = 0.5 * (moment(z, y) + moment(x, t))
            # Passive H1 ridge prediction score, whitened unit-covariance population convention.
            passive = (
                (z[:, :128].mT @ t[:, :128] * (z[:, 128:].mT @ t[:, 128:])).sum((1, 2))
                / 128**2
                / 1.1
            )
            loss = regression[:120].sum() + score[120:240].sum() + passive[240:].sum()
            g, h = torch.autograd.grad(loss, (u, w))
            with torch.no_grad():
                v = u + 0.04 * (g - u @ (u.mT @ g))
                # polar retraction preserves the predictor's basis
                e, b = torch.linalg.eigh(v.mT @ v)
                u = v @ (b * e.rsqrt()[:, None, :]) @ b.mT
                w = w + 0.1 * h
        print(k, len(rows))
    with (T / "sgd.csv").open("w") as fp:
        wr = csv.writer(fp)
        wr.writerow("rank method seed start step arm object".split())
        wr.writerows(rows)


if __name__ == "__main__":
    run()
