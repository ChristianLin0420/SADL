"""CPU-only checkpoint checks, descriptive PCA sensitivity and compute ledger."""

from .common import *
from .pilot import path
import importlib.metadata as md


def main(s):
    p = read(T / f"{s}_pilot.json")
    assert p["complete"]
    b = read(T / f"{s}_scoring.json")
    out = {}
    extra = {}
    for name, d in p["trials"].items():
        f = path(s, name)
        assert sha(f) == d["sha"]
        state = torch.load(f, map_location="cpu", weights_only=False)
        assert state["i"] == d["step"] and name in b["heads"]
        assert all(torch.isfinite(x).all() for x in state["model"].values())
        assert all(
            torch.isfinite(x).all()
            for v in state["opt"]["state"].values()
            for x in v.values()
            if torch.is_tensor(x)
        )
        row = dict(
            steps=int(state["aux"]["step"]),
            parameters=sum(x.numel() for x in state["model"].values()),
        )
        if state["ref"] is not None:
            a = state["aux"]
            h = state["ref"]
            assert torch.equal(a["noise"], h["noise"])
            row["ema_difference"] = float(
                torch.linalg.norm(a["sigma"] - h["sigma"])
                / torch.linalg.norm(h["sigma"])
            )
            row["ema_noise_equal"] = True
        out[name] = row
    for j, block in enumerate(p["blocks"]):
        x = block["parents"]["C"]
        z = np.load(R / f"{s}_{x}_moments.npz")["z"]
        row = []
        for v in [z[:512], z[512:]]:
            spectrum = np.linalg.eigvalsh(np.cov(v.reshape(-1, 192).T))[::-1]
            row.append(
                dict(
                    top=spectrum[:10].tolist(),
                    gap=float((spectrum[7] - spectrum[8]) / spectrum[7]),
                )
            )
        extra[x] = row
    pkgs = {
        k: md.version(k)
        for k in [
            "torch",
            "torchvision",
            "numpy",
            "scipy",
            "h5py",
            "clarabel",
            "hdf5plugin",
            "pymunk",
            "pygame",
            "stable-worldmodel",
        ]
        if any(
            d.name.lower().replace("_", "-") == k for d in md.distributions() if d.name
        )
    }
    files = {
        str(f): sha(f)
        for root in ["experiments/cpa_dynamic", "src/mh_peira_svreg/dynamic.py"]
        for f in ([Path(root)] if root.endswith(".py") else Path(root).glob("*.py"))
    }
    atomic_json(
        T / f"{s}_checkpoints.json",
        dict(trials=out, pca=extra, packages=pkgs, code=files),
    )
    print(s, "checkpoints verified", len(out))


if __name__ == "__main__":
    main(int(sys.argv[1]))
