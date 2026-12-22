"""Read the audited development assets only. Never update the source networks."""

import sys, time
from pathlib import Path
from experiments.cpa_interaction.base import (
    J,
    R,
    read,
    write,
    digest,
    core,
    probes,
    torch,
    np,
    DEVICE,
    UUID,
    verify,
)
from experiments.cpa_decision import fit
from experiments.cpa_interaction.train import Response, response
from experiments.cpa_timing.score import fixed

OUT = J.parent / "margin"
CACHE = Path("runs/margin")
PANELS = ("train", "rotation", "translation")


def init(seed, kind):
    assert seed in range(7520, 7524)
    v = verify(DEVICE)
    assert v["cuda_uuid"] == UUID[DEVICE]
    v.pop("process_listing")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    write(OUT / f"{seed}_{kind}_gpu.json", dict(**v, torch=str(torch.__version__)))
    print(v, flush=True)


def load(seed, name):
    p = R / "checkpoints" / f"{seed}_{name}.pt"
    assert digest(p) == read(J / "server_archive.json")[p.name]
    return torch.load(p, map_location="cpu", weights_only=False)


def model(seed, key):
    m = core.pilot_model(core.pilot_cell(seed, 64), 10)[0].cuda()
    w = load(seed, "B")["model"] if key == "B" else load(seed, key + "_weights")
    w.pop("gate", None)
    m.load_state_dict(w)
    return m.eval().requires_grad_(False)


def commands(a):
    return np.concatenate(
        (a.reshape(len(a), 32, -1), a.cumsum(2)[:, :, 4::5].reshape(len(a), 32, -1)), -1
    )


def panel(name):
    p = R / f"{name}.npz"
    c = R / f"clean_{name}.npz"
    assert digest(p) == read(J / f"{name}.json")["sha"]
    assert digest(c) == read(J / "background.json")[name]["sha"]
    return dict(np.load(p), **dict(np.load(c)))


def image(d):
    return np.concatenate([d["x"], d["aim"][:, None], d["alt"]], 1)


@torch.no_grad()
def run(s, keys):
    init(s, "frozen")
    panels = [panel(k) for k in PANELS]
    frames = np.stack(
        [
            np.load(folder / f"frame{i}.npy")
            for folder, ids in [(fit.R, range(768)), (R, range(40000, 40128))]
            for i in ids
        ]
    ).reshape(-1, 8, 224, 224, 3)
    a = np.concatenate([commands(d["actions"]) for d in panels])
    a = torch.tensor(a, dtype=torch.float32, device="cuda")
    a = ((a - a[:256].mean((0, 1))) / a[:256].std((0, 1)).clamp_min(0.01)).clamp(-5, 5)
    x = np.concatenate(list(map(image, panels)))
    val = dict(np.load(R / "val.npz"))
    for key in keys:
        start = time.time()
        m = model(s, key)
        z = (
            probes.features(m, x.reshape(-1, 224, 224, 3))[0]
            .reshape(-1, 5, 192)
            .astype("f")
        )
        n = core.extract(m, frames).reshape(-1, 4, 192)
        w = load(s, "head")
        w = {k: v.cuda() if torch.is_tensor(v) else v for k, v in w.items()}
        score = fixed(w, val, n[768:])
        prior = np.load(J / "score" / f"{s}_{key}.npz")["fixed"]
        err = float(abs(prior - score).max())
        assert err < 2e-5, err
        extra = {}
        if key in ["RC", "RF"]:
            h = Response(8).cuda()
            h.load_state_dict(load(s, key + "_readout")["weights"])
            for tag, ix in [("aux", [0, 1, 2]), ("alt", [3, 4, 2])]:
                extra[tag] = (
                    h(torch.tensor(z[:, ix], device="cuda"), a)[..., 7].cpu().numpy()
                )
            np.savez_compressed(OUT / f"{s}_{key}_aux.npz", **extra)
        path = CACHE / f"{s}_{key}.npz"
        np.savez(path, z=z, n=n)
        write(
            OUT / f"{s}_{key}_check.json",
            dict(seconds=time.time() - start, err=err, sha=digest(path)),
        )
        print(s, key, err, time.time() - start, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2:])
