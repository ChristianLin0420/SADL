import numpy as np


def solve(A, B):
    # Returns lower and upper bounds even if the numerical eigengap is tiny.
    D = A - B

    def top(t):
        d, U = np.linalg.eigh(B + t * D)
        U = U[:, d >= d[-1] - 1e-10 * max(1, abs(d[-1]))]
        v, V = np.linalg.eigh(U.T @ D @ U)
        return d[-1], v, U @ V

    left, right = 0.0, 1.0
    for i in range(80):
        t = [0.0, 1.0][i] if i < 2 else (left + right) * 0.5
        upper, s, U = top(t)
        if t == 0 and s[-1] >= 0:
            u = U[:, -1]
            break
        if t == 1 and s[0] <= 0:
            u = U[:, 0]
            break
        if s[0] <= 0 <= s[-1]:
            if s[-1] == s[0]:
                u = U[:, 0]
            else:
                z = s[-1] / (s[-1] - s[0])
                u = np.sqrt(z) * U[:, 0] + np.sqrt(1 - z) * U[:, -1]
            break
        if s[-1] < 0:
            left = t
        else:
            right = t
    else:
        u = U[:, 0]
    lower = min(u @ A @ u, u @ B @ u)
    return lower, upper, u, t
