"""Common splits, fresh GPU receipt and frozen image cache."""

from pathlib import Path
import json, time, os, hashlib
import numpy as np
import torch
from experiments.pusht.data import Bank, pixels
from experiments.preservation.bank import receipt
from protocol import pilot_cell
from train_mixed import pilot_model

R = Path("runs/visual")
D = Path("docs/mh_peira/conditional/pusht/evidence")
P = Path("runs/gate2af")
F = json.loads(Path("docs/mh_peira/gate2a4/finals.json").read_text())
SEEDS = range(4200, 4210)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def start(label):
    R.mkdir(exist_ok=True, parents=True)
    D.mkdir(exist_ok=True, parents=True)
    dump(D / (label + "_device.json"), receipt())


def model(s, key):
    net, _ = pilot_model(pilot_cell(s, 256), 10)
    path = (
        P / f"{s}_{key}" / "exports/pusht/weights_epoch_1.pt"
        if key in ("A", "E")
        else R / f"{s}_{key}.pt"
    )
    if key in ("A", "E"):
        assert sha(path) == F[f"{s}_{key}"]["weights"]
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.cuda().eval()


def setup():
    tags = {k: sha(P / k / "exports/pusht/weights_epoch_1.pt") for k in F}
    assert len(tags) == 40 and all(tags[k] == F[k]["weights"] for k in tags)
    dump(D / "inputs.json", tags)
    b = Bank(dev=True)
    rng = np.random.default_rng(634512)
    train, test = [
        [e for e in rng.permutation(b.ids[k]) if b.lengths[e] >= 41][:n]
        for k, n in [("train", 1280), ("test", 256)]
    ]
    ids = np.r_[train, test]
    assert len(np.unique(ids)) == 1536
    i = b.offset[ids] + (b.lengths[ids] - 40) // 2
    ix = i[:, None] + np.arange(0, 40, 5)
    rgb = np.lib.format.open_memmap(
        R / "frames.npy", mode="w+", shape=(len(i), 8, 224, 224, 3), dtype="uint8"
    )
    for n, t in enumerate(i):
        rgb[n] = b.rgb[ix[n]] if n < 1280 else b.file["pixels"][t : t + 40 : 5]
        if n % 200 == 0:
            print("cache", n, flush=True)
    rgb.flush()
    state = b.file["state"][:][ix]
    a = b.file["action"][:][i[:, None] + np.arange(35)].reshape(len(i), 7, 5, 2)
    assert np.isfinite(a).all()
    cmd = (a - b.info["mean"]) / b.info["std"]
    np.savez(R / "data.npz", state=state, a=a, cmd=cmd, ids=ids)
    dump(
        D / "split.json",
        dict(
            episodes=ids.tolist(),
            start=i.tolist(),
            source=b.info["sha256"],
            manifest=b.info["episodes"],
            mean=b.info["mean"],
            std=b.info["std"],
        ),
    )
    b.file.close()


@torch.no_grad()
def extract(net, frames):
    z = []
    for j in range(0, len(frames), 32):
        x = pixels(frames[j : j + 32].reshape(-1, 224, 224, 3).copy())
        o = net.eval().encode({"pixels": x[:, None]})
        z.append(o["emb"][:, 0].reshape(-1, 8, 192).float().cpu().numpy())
    z = np.concatenate(z)
    assert np.isfinite(z).all()
    return z


def main():
    start("freeze")
    if not (R / "data.npz").exists():
        setup()
    frames = np.load(R / "frames.npy", mmap_mode="r")
    for s in SEEDS:
        for key in ["A", "E"]:
            p = R / f"{s}_{key}.npy"
            if p.exists():
                continue
            tic = time.time()
            z = extract(model(s, key), frames)
            np.save(p, z)
            print(s, key, z.shape, z.std(), time.time() - tic, flush=True)


if __name__ == "__main__":
    main()
