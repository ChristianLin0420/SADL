"""Illustrative population calculation, not measurements on trained world models.
Run with Python 3 and NumPy. No data files or accelerator are required.
"""

import numpy as np

p, q, beta = 0.90, 0.95, 0.40
alpha, ridge, gamma = 0.20, 0.10, 1.0
assert beta**2 + p**2 < 1 and abs(q) < 1


def solve(history):
    # x_t = p*x_(t-1)+beta*a_(t-1)+innovation. Project both views
    # on the SAME history a_(t-1),...,a_(t-H), with independent unit actions.
    ru = p * (1 - beta**2 * sum(p ** (2 * i) for i in range(history)))
    ro = q

    def loss(v):
        s, theta, b, d = v
        c, h = np.cos(theta), np.sin(theta)
        r = ru * c * c + ro * h * h
        pred = (
            s * s * (1 + b * b - 2 * b * (p * c * c + q * h * h))
            + d * d
            - 2 * d * s * c * beta
        )
        reg = gamma * max(1 - s, 0) ** 2
        return pred + reg + alpha * (ridge * s * s - s * s * r / (2 * s * s + ridge))

    def radial(s):
        return 2 * (
            s * (1 - p * p - beta**2 + alpha * ridge)
            - gamma * max(1 - s, 0)
            - alpha * s * ridge * ru / (2 * s * s + ridge) ** 2
        )

    left, right = 0.0, 1.0
    assert radial(left) < 0 < radial(right)
    for _ in range(80):
        mid = (left + right) / 2
        if radial(mid) < 0:
            left = mid
        else:
            right = mid
    s = (left + right) / 2
    v = np.array([s, 0.0, p, s * beta])
    k = (
        2
        * s
        * s
        * (beta**2 - 2 * p * (q - p) - alpha * (ro - ru) / (2 * s * s + ridge))
    )
    h = 1e-4
    steps = h * np.eye(4)
    grad = np.array([(loss(v + i) - loss(v - i)) / (2 * h) for i in steps])
    H = np.array(
        [
            [
                (loss(v + i + j) - loss(v + i - j) - loss(v - i + j) + loss(v - i - j))
                / (4 * h * h)
                for i in steps
            ]
            for j in steps
        ]
    )
    eig = np.linalg.eigvalsh(H)
    assert np.max(abs(grad)) < 1e-7 and abs(k - H[1, 1]) < 1e-6
    print(
        f"H={history:2d} ru={ru:.6f} s*={s:.6f} curvature={k:+.6f} "
        f"grad_inf={max(abs(grad)):.2e} eigenvalues={eig}"
    )
    return k, eig


if __name__ == "__main__":
    results = [solve(h) for h in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 20)]
    assert results[0][1][0] > 0 and results[-1][1][0] < 0
