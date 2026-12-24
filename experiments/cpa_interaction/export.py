"""Archive only the extracted visual outcomes. No images required for plotting."""

from .train import *

if __name__ == "__main__":
    out = {}
    for k in ["train", "rotation", "translation"]:
        d = dict(np.load(R / f"{k}.npz"))
        out[k] = response(d)
        out[k + "_cue"] = d["rgb"]
        out[k + "_goal"] = d["target"]
        out[k + "_source"] = d["source"]
        out[k + "_motion"] = d["labels"][..., 2]
        print(k, out[k].shape, flush=True)
    v = dict(np.load(R / "val.npz"))
    d = distances(v["visible"], v["target"][:, None])
    out["natural"] = (d[..., 0] < 20) & (d[..., 1] < np.pi / 9)
    np.savez_compressed(J / "targets.npz", **out)
