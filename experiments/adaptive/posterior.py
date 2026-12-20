"""Contact-conditioned integration of the exact Gaussian decision function."""

from .controlled import *


def disk(mu, var, n):
    # Integrate the smaller variance coordinate over its standardized support.
    sd = var.clamp_min(1.0e-20).sqrt()[:, None]
    a, b = (mu / sd).unbind(-1)
    u, v = sd.unbind(-1)
    radius = np.sqrt(-2 * np.log(0.95))
    lo = (-radius / u - a).clamp(-9, 9)
    hi = (radius / u - a).clamp(-9, 9)
    x, w = map(dev, np.polynomial.legendre.leggauss(n))
    t = (x + 1) * (hi - lo)[..., None] / 2 + lo[..., None]
    top = (radius**2 - ((t + a[..., None]) * u[..., None]).square()).clamp_min(
        0
    ).sqrt() / v[..., None]
    cdf = torch.special.ndtr
    prob = cdf(top - b[..., None]) - cdf(-top - b[..., None])
    return ((prob * (-0.5 * t * t).exp()) @ w) * (hi - lo) / (2 * np.sqrt(2 * np.pi))


def evaluate(case, prof):
    data = np.load(E / f"{case}_{int(prof)}.npz")
    W = dev(data["encoder"])
    q = dev(Q)
    r = W @ q
    K = r.mT @ r
    eig, basis = torch.linalg.eigh(dev(np.eye(2)) - K)
    gen = torch.Generator(device="cuda").manual_seed(52880)
    out = []
    curves = []
    # Stratified on positive cases. E[C g(Z)] = E[q(Z) g(Z)].
    for i, s in enumerate(seeds):
        m = len(labels)
        sl = slice(i * m, (i + 1) * m)
        x = torch.randn(16384, 6, device="cuda", dtype=torch.double, generator=gen)
        u = torch.rand(16384, 2, device="cuda", dtype=torch.double, generator=gen)
        polar_angle = u[:, 1] * 2 * np.pi
        new = (-2 * torch.log1p(-p * u[:, :1])).sqrt() * torch.stack(
            [polar_angle.cos(), polar_angle.sin()], 1
        )
        x = x + (new - x @ q) @ q.T
        mu = (x @ W[sl].mT) @ r[sl] @ basis[sl]
        var = eig[sl]
        probs = disk(mu, var, 48).clamp(1e-18, 1.0)
        other = disk(mu[:, :1024], var, 80)
        diff = (probs[:, :1024] - other).abs().mean(1).cpu().numpy()
        pred = probs.cpu().numpy()
        for j, name in enumerate(labels):
            values = pred[j]
            t = np.linspace(0, 1, 41)
            cost = p * (1 - t - np.maximum(0, 1 - t[:, None] / values).mean(1))
            k = K[i * m + j].cpu().numpy()
            lb = (-0.95 * np.log(0.95)) ** 2 / 4 * (2 - np.trace(k @ k))
            key = [s, case, "profile" if prof else "joint", name]
            out.append(
                key
                + [
                    cost[10],
                    0.5 * p * (1 - values.mean()),
                    lb,
                    p * np.mean((values > 0.25) / values),
                    diff[j],
                ]
            )
            for price, c in zip(t, cost):
                curves.append(key + [price, c])
    return out, curves


if __name__ == "__main__":
    (E / "posterior_device.json").write_text(json.dumps(receipt()))
    rows = []
    curves = []
    for case in cases:
        for prof in (False, True):
            t, c = evaluate(case, prof)
            rows += t
            curves += c
            print(case, prof, flush=True)
    pd.DataFrame(
        rows, columns="seed case fit method excess integrated bound act error".split()
    ).to_csv(E / "posterior.csv", index=False)
    pd.DataFrame(curves, columns="seed case fit method price gap".split()).to_csv(
        E / "prices.csv.gz", index=False
    )
