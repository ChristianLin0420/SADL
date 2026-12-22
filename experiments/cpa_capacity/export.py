"""Independent feature-space replay of deployment scores and transfer to held-out proposals."""

from .solve import *


@torch.no_grad()
def run(s):
    setup(f"{s}_export")
    w, h = restore(s, "B")
    updates = torch.load(D / f"{s}_updates.pt", weights_only=True)
    a, y, x = prep(s, "conflict")
    m = phi(design(a, x[0, :, 2], np.zeros((len(a), 10, 2))), w, h)[:, :, 0]
    z = (x[0, :, :2] - w["center"]) / w["scale"]
    f = (x[1, :, :2] - w["hmu"]) / w["hsd"]
    np.savez_compressed(
        O / f"{s}_factors.npz",
        f=f.cpu().numpy(),
        z=z.cpu().numpy(),
        C=w["C"].cpu().numpy(),
        m=m.cpu().numpy(),
        W=updates["CPA"].cpu().numpy(),
        Z=updates["zonly"].cpu().numpy(),
    )
    scores = np.load(O / f"{s}_scores.npz")
    residuals = {}
    other = {}
    for key, kind in [("B", "pool"), ("B", "natural"), ("H", "pool"), ("S", "pool")]:
        w, h = restore(s, key, kind)
        name = key if kind == "pool" else "original"
        for tag in ["natural", "random", "dev", "conflict", "arm", "tint", "shift"]:
            if tag in ["natural", "random"]:
                v = np.load(R / "val.npz")
                start = 0 if tag == "natural" else 32
                obs = T(hist(s, key)["n"][768:])
                feature = obs[:, 2]
                pre = T(hist(s, "cls")["n"][768:, 2])
                design_x = design(
                    v["actions"][:, start : start + 32], obs[:, 3], v["context"]
                )
            else:
                v = np.load(D / f"{tag}.npz")
                obs = T(np.load(D / f"{s}_{tag}_{key}.npy"))
                feature = obs[0, :, :2].reshape(-1, 192)
                pre = obs[1, :, :2].reshape(-1, 192)
                design_x = design(
                    v["actions"], obs[0, :, 2], np.zeros((len(obs[0]), 10, 2))
                ).repeat_interleave(2, 0)
            readout = phi(design_x, w, h)[:, :, 0].double()
            std = (feature - w["center"]) / w["scale"]
            for method in [name] + (MODES if name == "B" else []):
                adjusted = std.double()
                if method in MODES:
                    u = (
                        std
                        if method in ["zonly", "privileged_z"]
                        else (pre - w["hmu"]) / w["hsd"]
                    )
                    adjusted = adjusted + u.double() @ updates[method].double()
                val = (
                    (readout[..., 0] + (readout[..., 1:] * adjusted[:, None]).sum(2))
                    .cpu()
                    .numpy()
                )
                if tag == "random":
                    other[method] = val
                    continue
                ref = scores[method + "_" + tag]
                residuals[method + "_" + tag] = [
                    float(abs(val - ref).max()),
                    int((val.argmax(1) != ref.argmax(1)).sum()),
                ]
    np.savez_compressed(O / f"{s}_random.npz", **other)
    (O / f"{s}_replay.json").write_text(json.dumps(residuals))
    print(
        s, max(a for a, b in residuals.values()), sum(b for a, b in residuals.values())
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
