"""Independent paired samples and training-only enrichment."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, time
from experiments.cpa_capacity import banks as b

D = Path("runs/compatibility")
O = Path("docs/mh_peira/conditional/compatibility")
b.D, b.O = D, O


def main():
    t = time.time()
    with ProcessPoolExecutor(
        8, mp_context=mp.get_context("spawn"), initializer=b.scenes.init
    ) as pool:

        def get(i, n):
            return list(
                pool.map(
                    b.sample,
                    [
                        (j, "rotation" if j % 2 == 0 else "translation", None)
                        for j in range(i, i + n)
                    ],
                    chunksize=2,
                )
            )

        for tag, base, n in [
            ("fit", 71000, 1024),
            ("dev", 73000, 256),
            ("paired", 74000, 512),
        ]:
            if (O / f"{tag}_truth.npz").exists():
                continue
            rows = []
            for i in range(base, base + n, 64):
                rows += get(i, 64)
                print(tag, len(rows), round(time.time() - t), flush=True)
            b.save(tag, rows)
        if (O / "conflict_truth.npz").exists():
            return
        good = []
        screen = []
        for i in range(76000, 84000, 128):
            for v in get(i, 128):
                y = v["y"][..., 8]
                ok = bool(y.max(1).min() and not y.min(0).max())
                screen.append((v["id"], int(ok)))
                if ok:
                    good.append(v)
            print(len(screen), len(good), round(time.time() - t), flush=True)
            if len(good) >= 128:
                break
        np.savetxt(
            O / "screen.csv",
            screen,
            fmt="%d",
            delimiter=",",
            header="id,conflict",
            comments="",
        )
        assert len(good) >= 128
        b.save("conflict", good[:128])


if __name__ == "__main__":
    main()
