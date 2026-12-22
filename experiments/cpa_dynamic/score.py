"""Read-only scoring worker. Validation never feeds back into training."""

from .common import *
from .pilot import path
from experiments.cpa_decision import fit as f
from experiments.cpa_timing.score import fixed
from experiments.cpa_decision.tasks import distances
import time


def run(s):
    start(s, "score")
    f.T = 128
    fit = dict(np.load(f.D / "fit.npz"))
    val = dict(np.load(R / "val.npz"))
    meta = read(f.D / "tasks.json")
    frames = np.stack(
        [
            np.load(folder / f"frame{i}.npy")
            for folder, indices in [(f.R, range(768)), (R, range(30000, 30128))]
            for i in indices
        ]
    ).reshape(-1, 8, 224, 224, 3)
    h = hashlib.sha256(frames.tobytes()).hexdigest()
    d = distances(val["visible"], val["target"][:, None])
    rgb = (d[..., 0] < 20) & (d[..., 1] < np.pi / 9)
    raw = {"rgb_target": rgb}
    checks = {}
    net = core.pilot_model(core.pilot_cell(s, 256), 10)[0].cuda().eval()

    def apply(name):
        z = None
        then = time.monotonic()
        if name == "rgb":
            z = np.concatenate([f.rgb(fit), f.rgb(val)])
        visual = name not in ("actions", "rgb")
        result = {}
        if visual:
            cp = path(s, name)
            assert sha(cp) == report["trials"][name]["sha"]
            net.load_state_dict(
                torch.load(cp, map_location="cpu", weights_only=False)["model"]
            )
            z = extract(net, frames).reshape(-1, 4, 192)
            calnative = f.evaluate(net, z[576:768], fit, slice(576, None), meta)
            result["native"] = f.evaluate(net, z[768:], val, slice(None), meta)
        cal, score, loss, w = f.train_head(s, fit, val, z)
        result.update(
            sw=score[:, :, 0], constant=score[:, :, 3], motion=score[:, :, 12]
        )
        audit = {}
        if visual:
            audit = f.protect(
                cal[:, :, 0], calnative.argmin(1), fit["labels"][576:, :, 0]
            )
            if name == "H2":
                atomic_torch(R / f"{s}_reference_head.pt", w)
            if name != "fork" and name.endswith("2"):
                weights = torch.load(R / f"{s}_reference_head.pt", weights_only=True)
                result["fixed"] = fixed(weights, val, z[768:])
                if name == "H2":
                    np.testing.assert_allclose(result["fixed"], result["sw"], atol=2e-6)
        for k, v in result.items():
            assert np.isfinite(v).all()
            raw[name + "_" + k] = v
        checks[name] = dict(loss=loss, seconds=time.monotonic() - then, **audit)
        print(s, "scored", name, flush=True)

    for x in ["actions", "rgb"]:
        apply(x)
    while True:
        p = T / f"{s}_pilot.json"
        if p.exists():
            report = read(p)
            for name in report["trials"]:
                if name not in checks:
                    apply(name)
            if report.get("complete"):
                break
        time.sleep(8)
    np.savez_compressed(T / f"{s}_scores.npz", **raw)
    atomic_json(
        T / f"{s}_scoring.json",
        dict(
            frames=h,
            heads=checks,
            peak=torch.cuda.max_memory_allocated(),
            sha=sha(T / f"{s}_scores.npz"),
        ),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
