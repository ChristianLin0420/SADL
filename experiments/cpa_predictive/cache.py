"""Export factors needed to reconstruct a modified projection without a GPU."""

from experiments.cpa_encoder_dynamics.rescue import load, checkpoint
from experiments.cpa_encoder_dynamics.common import (
    DEVICE,
    UUID,
    verify,
    torch,
    np,
    write,
    digest,
)
from experiments.pusht.data import pixels
from pathlib import Path
import sys, time, json

R = Path("runs/cpa_predictive")
O = Path("docs/mh_peira/conditional/predictive")
C = Path("runs/compatibility")


def setup(tag):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rec = verify(DEVICE)
    assert rec["cuda_uuid"] == UUID[DEVICE]
    rec.pop("process_listing", None)
    write(O / f"{tag}_device.json", dict(**rec, torch=str(torch.__version__)))


def frames(tag):
    if tag == "design":
        return np.load("runs/encoder_dynamics/design.npy")
    if tag == "natural":
        return np.stack([np.load(C / f"frame{i}.npy") for i in range(90000, 90512)])
    if tag == "decision":
        return np.stack(
            [
                np.load(r / f"frame{i}.npy")
                for r, ids in [
                    (Path("runs/decision"), range(768)),
                    (Path("runs/cross"), range(40000, 40128)),
                ]
                for i in ids
            ]
        )
    if tag == "train":
        return np.load("runs/visual/frames.npy", mmap_mode="r")[512:768]
    if tag == "sweeps":
        d = np.load("runs/cross/new_sweeps.npz")
        return np.stack([d[k] for k in ("agent", "block", "rotation")])
    a = np.load(C / f"{tag}.npz")
    if tag in ["paired", "conflict"]:
        return np.concatenate([a["x"], a["aim"][:, None]], 1)
    return a["x"]


@torch.no_grad()
def save(s, k, model, tag, x):
    path = R / f"{s}_{k}_{tag}.npz"
    if path.exists():
        return
    buf = []
    hook = model.projector.net[3].register_forward_pre_hook(
        lambda m, inp: buf.append(inp[0].detach().reshape(-1, 2048).cpu().numpy())
    )
    z = []
    h = []
    for chunk in range(0, len(x), 256):
        out = model.encode({"pixels": pixels(x[chunk : chunk + 256])[:, None]})
        z.append(out["emb"].reshape(-1, 192).cpu().numpy())
        h.append(out["h_cls"].reshape(-1, 192).cpu().numpy())
    hook.remove()
    z = np.concatenate(z)
    h = np.concatenate(h)
    v = np.concatenate(buf)
    l = model.projector.net[3]
    w = l.weight.cpu().numpy()
    b = l.bias.cpu().numpy()
    err = abs(v[:64] @ w.T + b - z[:64]).max()
    assert len(z) == len(x) == len(v) and np.isfinite(v).all() and err < 0.0001, err
    tmp = path.with_suffix(".tmp.npz")
    values = dict(z=z, h=h, v=v.astype("f2"))
    if tag == "fit":
        values.update(w=w, b=b)
    np.savez(tmp, **values)
    tmp.replace(path)
    print(s, k, tag, len(v), err, flush=True)


def run(s, lane):
    setup(f"cache_{s}_{lane}")
    t = time.time()
    models = {k: load(s, k) for k in (["101", "A"] if lane == 0 else ["100", "H"])}
    for tag in [
        "fit",
        "dev",
        "design",
        "paired",
        "conflict",
        "train",
        "sweeps",
        "natural",
        "decision",
    ]:
        x = frames(tag).reshape(-1, 224, 224, 3)
        for k, m in models.items():
            save(s, k, m, tag, x)
    write(
        O / f"cache_{s}_{lane}.json",
        dict(
            seconds=time.time() - t,
            peak=torch.cuda.max_memory_allocated(),
            sha={k: digest(checkpoint(s, k)) for k in models},
        ),
    )


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
