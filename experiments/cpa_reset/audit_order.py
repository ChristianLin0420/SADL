import numpy as np
from .cache import Data
from .order import order


def audit():
    d = Data()
    for seed in (9501, 9502, 9503):
        steps = len(d.index) // 256
        j = (
            np.random.default_rng(seed)
            .permutation(d.index)[: steps * 256]
            .reshape(steps, 256)
        )
        a, b = [order(d, j, seed, p) for p in ("hi", "lo")]
        n = round(0.2 * steps) // 2
        assert np.array_equal(a[:n], b[n : 2 * n]) and np.array_equal(
            a[n : 2 * n], b[:n]
        )
        assert np.array_equal(a[2 * n :], b[2 * n :]) and np.array_equal(
            a[2 * n :], j[2 * n :]
        )
        print(seed, steps, n, "ok")


if __name__ == "__main__":
    audit()
