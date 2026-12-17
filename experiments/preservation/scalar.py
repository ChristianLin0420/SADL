"""Check the idealized constrained rotation against an explicit least-squares fit."""

import numpy as np

# Orthogonal, centered, unit-variance teacher and object on four points.
u = np.array([-1.0, -1.0, 1.0, 1.0])
o = np.array([1.0, -1.0, 1.0, -1.0])
p, q, beta, alpha, ridge, s = 0.90, 0.95, 0.40, 0.2, 0.1, 0.953537
ru = p * (1 - beta**2 * sum(p ** (2 * j) for j in range(10)))
D = beta**2 - 2 * p * (q - p) - alpha * (q - ru) / (2 * s * s + ridge)
assert D < 0
for e in [0.01, 0.05, 0.1, 0.2, 0.5, 0.95]:
    v = np.linspace(0, e, 1001)
    z = s * (np.sqrt(1 - v[:, None]) * u + np.sqrt(v[:, None]) * o)
    ell = (z @ u) / (z * z).sum(1)
    residual = np.mean((u - z * ell[:, None]) ** 2, axis=1)
    np.testing.assert_allclose(residual, v, atol=1e-12, rtol=0)
    # Profile the predictor from the state and action moments directly.
    b = (1 - v) * p + v * q
    d = s * beta * np.sqrt(1 - v)
    pred = (
        s * s * (1 + b * b - 2 * b * ((1 - v) * p + v * q))
        + d * d
        - 2 * d * s * beta * np.sqrt(1 - v)
    )
    energy = s * s * (ridge - ((1 - v) * ru + v * q) / (2 * s * s + ridge))
    loss = pred + (1 - s) ** 2 + alpha * energy
    np.testing.assert_allclose(
        loss - loss[0], s * s * (D * v - (q - p) ** 2 * v * v), atol=1e-12, rtol=0
    )
    assert (np.diff(loss) < 0).all() and loss.argmin() == len(loss) - 1
    print(
        f"tolerance {e:.2f}   best v {v[loss.argmin()]:.2f}   loss change {loss[-1]-loss[0]:.7f}"
    )
