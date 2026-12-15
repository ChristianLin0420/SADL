"""Lossless cache on tmpfs. Cache content is keyed by the verified dataset."""

from pathlib import Path
import ctypes as ct
import os
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from experiments.pusht.design import digest
from .fetch import DEST, SHA

ROOT = DEST.parent
CACHE = Path("/dev/shm") / ("agent2_cube_" + SHA[:16])
N = 224 * 224 * 3
STRIDE = N + N // 255 + 16


def lib():
    return ct.CDLL(str(ROOT / "frames.so"))


def ptr(x):
    return ct.c_void_p(x.ctypes.data)


class Images:
    def __init__(self):
        self.f = lib()
        self.buf = np.memmap(CACHE / "frames", mode="r", dtype="u1")
        self.pos = np.load(CACHE / "pos.npy")
        assert (
            self.pos[-1] == len(self.buf)
            and self.pos[0] == 0
            and np.diff(self.pos).min() > 0
        )

    def __call__(self, idx):
        ix = np.ascontiguousarray(idx, dtype=np.int64).ravel()
        assert 0 <= ix.min() <= ix.max() < len(self.pos) - 1
        out = np.empty((len(ix), 224, 224, 3), dtype=np.uint8)
        if not self.f.unpack(len(ix), ptr(self.buf), ptr(self.pos), ptr(ix), ptr(out)):
            raise RuntimeError("corrupted image cache")
        return out


def main():
    assert digest(DEST) == SHA
    CACHE.mkdir(exist_ok=True, mode=0o700)
    threads = lib()
    with h5py.File(DEST, rdcc_nbytes=32 << 20) as f:
        x = f["pixels"]
        if not (CACHE / "pos.npy").exists():
            assert x.shape == (2010000, 224, 224, 3) and x.dtype == np.uint8
            size = np.empty(len(x), dtype="i4")
            out = np.empty((1000, STRIDE), dtype="u1")
            with (CACHE / "frames").open("wb") as z:
                for i in range(0, len(x), 1000):
                    a = x[i : i + 1000]
                    v = size[i : i + 1000]
                    assert threads.pack(len(a), ptr(a), ptr(out), ptr(v))
                    os.writev(
                        z.fileno(), [memoryview(s)[: int(n)] for s, n in zip(out, v)]
                    )
                    if i % 100000 == 0:
                        print(i, z.tell(), flush=True)
                assert z.tell() == size.sum()
            np.save(CACHE / "pos.npy", np.r_[0, size.cumsum()])
        fetch = Images()
        for i in np.linspace(0, len(x) - 100, 40, dtype=int):
            assert np.array_equal(fetch(np.arange(i, i + 100)), x[i : i + 100])
        print("checked 4000 frames", len(fetch.buf), flush=True)


if __name__ == "__main__":
    main()
