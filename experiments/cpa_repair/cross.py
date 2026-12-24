"""Predict both poses' commands on the other pose to measure actual interactions."""

from .common import *
from experiments.cpa_escape.cache import roll
from experiments.cpa_feedback.common import load as teacher


@torch.inference_mode()
def run(j, n):
    mark(f"cross{j}")
    m = teacher()
    for b in range(j, 160, n):
        path = T / f"pilot/{b}.npz"
        if path.exists():
            continue
        tag = f"1_{b:03d}.npz"
        with np.load(R / "escape/blocks" / tag) as v:

            def partner(x):
                return np.stack([x[::2, 15:], x[1::2, :15]], 1).reshape(
                    16, 15, *x.shape[2:]
                )[:, cols]

            a = partner(v["a"])
            t = partner(v["target"])
            y = partner(v["hit"]).any(2)
            assert np.array_equal(
                a,
                load(1, b)["a"].reshape(8, 2, 8, 25, 2)[:, ::-1].reshape(16, 8, 25, 2),
            )
            z = torch.tensor(v["z"], device="cuda")
            p = roll(m, z[:, :1].expand(-1, 8, -1), torch.tensor(a, device="cuda"))
            save(path, p=p, a=a, t=t, y=y)
        if b % 32 < n:
            print(b)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
