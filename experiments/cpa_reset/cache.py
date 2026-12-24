import ctypes as c, sys, os, time
from pathlib import Path
import h5py, hdf5plugin, numpy as np

T = Path("/dev/shm/agent2_fb14/reset")
DATA = "/root/shared_wm_data/hf/datasets/pusht_expert_train.h5"
lz = c.CDLL("liblz4.so")
for f in (lz.LZ4_compress_default, lz.LZ4_decompress_safe):
    f.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int]
B = 224 * 224 * 3


def run(j, n):
    f = h5py.File(DATA, "r")
    start = time.time()
    buf = c.create_string_buffer(2 * B)
    if j == 0:
        np.savez(
            T / "meta.npz",
            **{k: f[k][:] for k in ("action", "ep_offset", "ep_len", "state")},
        )
    for i in range(j, 234, n):
        p = T / f"images/{i}"
        if p.with_suffix(".npy").exists():
            continue
        off = [0]
        with p.open("wb") as g:
            for k in range(i * 10000, min(i * 10000 + 10000, len(f["pixels"])), 500):
                x = f["pixels"][k : k + 500]
                for row in x:
                    size = lz.LZ4_compress_default(row.ctypes.data, buf, B, 2 * B)
                    assert size > 0
                    g.write(buf[:size])
                    off.append(g.tell())
        np.save(p, off)
        print(i, off[-1], time.time() - start)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))


class Data:
    def __init__(self):
        self.files = {}
        v = np.load(T / "meta.npz")
        self.x = v["state"]
        self.a = v["action"]
        self.offset = v["ep_offset"].flatten().astype(int)
        self.l = v["ep_len"].flatten().astype(int)
        self.ep = np.repeat(np.arange(len(self.l)), self.l)
        self.start = self.offset[self.ep]
        self.ids = np.random.default_rng(93051).permutation(
            np.flatnonzero(self.l >= 40)
        )
        self.train, self.probe, self.val = np.split(
            self.ids, [int(0.9 * len(self.ids)), int(0.95 * len(self.ids))]
        )
        self.index = np.concatenate(
            [
                np.arange(i, i + t - 39)
                for i, t in zip(self.offset[self.train], self.l[self.train])
            ]
        )

    def read(self, idx):
        out = np.empty((idx.size, 224, 224, 3), np.uint8)
        ptr = out.ctypes.data
        for k, i in enumerate(idx.flatten()):
            b, r = divmod(int(i), 10000)
            if b not in self.files:
                p = T / f"images/{b}"
                while not p.with_suffix(".npy").exists():
                    time.sleep(0.5)
                self.files[b] = (
                    np.memmap(p, mode="r", dtype="u1"),
                    np.load(p.with_suffix(".npy")),
                )
            x, off = self.files[b]
            assert (
                lz.LZ4_decompress_safe(
                    x.ctypes.data + int(off[r]),
                    ptr + k * B,
                    int(off[r + 1] - off[r]),
                    B,
                )
                == B
            )
        return out

    def actions(self, idx):
        j = idx[:, None] + np.arange(-5, 40)
        return np.where((j >= self.start[idx, None])[..., None], self.a[j], 0)
