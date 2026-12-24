"""Replay the same intervention distribution with an independent physical setting."""

from experiments.cpa_interaction import scenes as sc
from experiments.cpa_interaction.background import fresh
from experiments.cpa_interaction.cache import J, read, write, R, digest, np
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor


def setup():
    sc.init()
    sc.tasks.env.damping = 0.5
    original = sc.tasks.env.reset

    def reset(*args, **kwargs):
        v = original(*args, **kwargs)
        assert abs(sc.tasks.env.space.damping - 0.5) < 1e-8
        return v

    sc.tasks.env.reset = reset


def main():
    out = J.parent / "margin"
    with ProcessPoolExecutor(
        8, mp_context=mp.get_context("spawn"), initializer=setup
    ) as pool:
        for tag, base in [("rotation", 10000), ("translation", 20000)]:
            rows = []
            for row in pool.map(
                fresh, [(base + i, tag) for i in range(128)], chunksize=2
            ):
                rows.append(row)
                if len(rows) % 16 == 0:
                    print(tag, len(rows), flush=True)
            x, g, a, _, y, h, alt = map(np.stack, zip(*rows))
            np.testing.assert_array_equal(h, read(J / f"{tag}.json")["hashes"])
            np.testing.assert_array_equal(a, np.load(R / f"{tag}.npz")["actions"])
            np.testing.assert_array_equal(x, np.load(R / f"clean_{tag}.npz")["x"])
            np.savez_compressed(Path("runs/margin") / f"{tag}.npz", x=x, aim=g, alt=alt)
            np.savez_compressed(out / f"{tag}_damped.npz", y=y)
            print(tag, "done", flush=True)


if __name__ == "__main__":
    main()
