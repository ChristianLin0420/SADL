"""Recover per-code Gaussian posterior with deterministic disk quadrature."""

from .controlled import *
from .plan import tau2


def posterior(mean, eigen, level):
    # Integrate over x_1 = r sin(t), marginalizing the second coordinate by CDF.
    ten = lambda v: torch.as_tensor(v, device="cuda", dtype=torch.double)
    x, w = np.polynomial.legendre.leggauss(level)
    t = ten(x) * np.pi / 2
    w = ten(w) * np.pi / 2
    radius = np.sqrt(2 * tau2)
    s = eigen.sqrt()[:, None, :, None]
    a, b = (mean.unsqueeze(-1) / s).unbind(2)
    u, v = s.unbind(2)
    top = radius * t.cos()
    dens = (-0.5 * (radius * t.sin() / u - a) ** 2).exp() / (np.sqrt(2 * np.pi) * u)
    return (
        (torch.special.ndtr(top / v - b) - torch.special.ndtr(-top / v - b))
        * dens
        * top
        * w
    ).sum(-1)


def run():
    (E / "decision_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    rows = []
    for fit in ["joint", "stochastic"]:
        saved = np.load(E / (fit + ".npz"))
        w = saved["encoder"].reshape(16, len(bs), len(names), 4, 6)
        for seed in range(16):
            arr = w[seed, bs.index(0.402)]
            rng = np.random.default_rng(135813 + seed)
            x = rng.normal(size=(65536, 6))
            obs = x @ arr.transpose(0, 2, 1)
            estimate = obs @ arr[:, :, 2:4]
            cov = np.eye(2) - arr[:, :, 2:4].transpose(0, 2, 1) @ arr[:, :, 2:4]
            val, vec = np.linalg.eigh(cov)
            mean = (x[:, :2] - estimate) @ vec
            contact = np.square(x @ Q).sum(1) <= tau2
            ten = lambda v: torch.as_tensor(v, device="cuda", dtype=torch.double)

            def predict(n):
                return (
                    torch.cat(
                        [
                            posterior(v, ten(val), n)
                            for v in ten(mean).split(4096, dim=1)
                        ],
                        1,
                    )
                    .cpu()
                    .numpy()
                )

            pred = predict(48)
            diff = np.abs(pred - predict(24))
            for j, key in enumerate(names):
                take = pred[j] > 0.25
                rows.append(
                    dict(
                        seed=seed,
                        method=key,
                        fit=fit,
                        quad=diff[j].max(),
                        smallest=val[j].min(),
                        act=take.mean(),
                        excess=np.where(contact, 0.75 * (~take), 0.25 * take).mean(),
                        benefit=((contact - 0.25) * take).mean(),
                        belief=(pred[j] - 0.25).clip(0).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(E / "decision.csv", index=False)


if __name__ == "__main__":
    run()
