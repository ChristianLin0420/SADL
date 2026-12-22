"""Legacy switched head and equally refitted post-update diagnostic."""

from .solve import *
from experiments.cpa_margin import study as prev
from mh_peira_svreg.margin import costs, risks


def run(s):
    setup(f"{s}_refit")
    fitdata = np.load(fit.D / "fit.npz")
    val = np.load(R / "val.npz")
    d = np.load(R / "train.npz")
    o = old(s, "B")[:, :256]
    cached = [T(hist(s, k)["n"]) for k in ["B", "cls"]]
    trainx = prev.inputs(d["actions"], np.zeros((256, 10, 2))).repeat_interleave(2, 0)
    xn = prev.inputs(fitdata["actions"][:576], fitdata["context"][:576])
    xf = torch.cat([trainx, xn])
    y = torch.cat(
        [T(d["labels"]).flatten(0, 1), T(fitdata["labels"][:576])[:, :, [0, 2, 3]]]
    )
    c = costs(y[:512, :, 0].reshape(-1, 2, 32))
    z0, h0 = [torch.cat([prev.paired(o[j]), cached[j][:576]]) for j in range(2)]
    mu0 = h0.mean((0, 1))
    sd0 = h0.std((0, 1)).clamp_min(0.01)
    scale = z0.std((0, 1)).clamp_min(0.01)

    def fitone(z):
        net, mu, sd = prev.pool(s, prev.features(z, xf), y)
        return lambda x, f: prev.success(
            net(((prev.features(f, x) - mu) / sd).clamp(-6, 6))
        )

    fn = fitone(z0)

    def objective(v):
        scores = fn(xf, z0 + ((h0 - mu0) / sd0 @ v) * scale)
        err = scores - y[..., 0]
        anchor = err.square().mean() + (err - err.mean(1, keepdim=True)).square().mean()
        return anchor + 0.1 * risks(scores[:512].reshape(-1, 2, 32), c, 0.05).mean(0)

    v, steps = prev.descend(objective, "CPA")
    print("legacy", len(steps), flush=True)
    w, _ = restore(s, "B")
    updates = torch.load(D / f"{s}_updates.pt", weights_only=True)
    data = {}
    for tag in ["dev", "conflict", "shift", "arm", "tint"]:
        z, h = T(np.load(D / f"{s}_{tag}_B.npy"))
        a = np.load(D / f"{tag}.npz")["actions"]
        data[tag] = (
            prev.inputs(a, np.zeros((len(a), 10, 2))).repeat_interleave(2, 0),
            prev.paired(z),
            prev.paired(h),
        )
    data["natural"] = (
        prev.inputs(val["actions"][:, :32], val["context"]),
        cached[0][768:],
        cached[1][768:],
    )
    out = {}
    for mode in [
        "B",
        "legacy",
        "CPA",
        "ordinary",
        "direct",
        "zonly",
        "margin",
        "free",
        "privileged",
    ]:

        def adapt(z, h):
            if mode == "B":
                return z
            if mode == "legacy":
                return z + ((h - mu0) / sd0 @ v) * scale
            f = (
                (z - w["center"]) / w["scale"]
                if mode == "zonly"
                else (h - w["hmu"]) / w["hsd"]
            )
            return z + (f @ updates[mode]) * w["scale"]

        pred = fn if mode in ["B", "legacy"] else fitone(adapt(z0, h0))
        with torch.no_grad():
            for tag, (x, z, h) in data.items():
                out[mode + "_" + tag] = pred(x, adapt(z, h)).cpu().numpy()
        print(mode, flush=True)
    np.savez_compressed(O / f"{s}_refit.npz", **out)


if __name__ == "__main__":
    run(int(sys.argv[1]))
