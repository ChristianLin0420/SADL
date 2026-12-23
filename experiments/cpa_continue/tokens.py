"""Supplementary visual-history intervention. Primary screen remains unchanged."""

from .screen import T, mark, run as fit
import os
from experiments.cpa_escape.collect import paired, native, source, env, pixels, load
import torch, numpy as np, sys, time


@torch.no_grad()
def prep(j, n):
    mark(f"tokens{j}")
    m = load()
    e = env()
    f, _ = source()
    for k, b in [(k, b) for k in range(2) for b in range(80 * (k + 1))][j::n]:
        dest = T / f"token{k}_{b:03d}.npy"
        if dest.exists():
            continue
        ids = np.load(T.parent / "escape/blocks" / f"{k}_{b:03d}.npz")["ids"]
        x, g, rgb, prev = paired(e, ids) if k else native(f, ids)
        lag = (
            rgb[:, 0]
            if k
            else np.stack([f["pixels"][int(f["ep_offset"][i]) + s - 5] for i, s in ids])
        )
        inp = pixels(
            np.stack([lag, rgb[:, 0], rgb[:, 1]], 1).reshape(-1, 224, 224, 3)
        ).float()
        h = m.encoder(
            inp, interpolate_pos_encoding=True, output_hidden_states=True
        ).hidden_states[5][:, 1:]
        assert h.shape[1:] == (256, 192)
        pool = h.reshape(16, 3, 2, 8, 2, 8, 192).mean((3, 5)).reshape(16, 3, 768)
        np.save(dest, torch.nn.functional.layer_norm(pool, (768,)).cpu().numpy())
        if b % 20 < 2:
            print(k, b)


if __name__ == "__main__":
    prep(*map(int, sys.argv[1:]))
