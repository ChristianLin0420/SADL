"""A shared projected update using an anchored multi-output affine decoder."""

from .cert import *
from experiments.cpa_decision.tasks import visible
import time

MODES = "ordinary direct margin CPA free zonly privileged privileged_z shuffle".split()


def context(s, tag, key, w, h):
    if tag == "natural":
        raw = np.load(R / "val.npz")
        x = T(hist(s, key)["n"][768:])
        goal = x[:, 3]
        f = T(hist(s, "cls")["n"][768:, 2]) if key == "B" else None
        z = x[:, 2]
        ctx = raw["context"]
    else:
        raw = np.load(D / f"{tag}.npz")
        x = T(np.load(D / f"{s}_{tag}_{key}.npy"))
        goal = x[0, :, 2]
        z = x[0, :, :2].flatten(0, 1)
        f = x[1, :, :2].flatten(0, 1)
        ctx = np.zeros((len(goal), 10, 2))
    a = phi(design(raw["actions"][:, :32], goal, ctx), w, h)
    if tag != "natural":
        a = a.repeat_interleave(2, 0)
    z = (z - w["center"]) / w["scale"]
    if key == "B":
        f = (f - w["hmu"]) / w["hsd"]
    return a, z, f


def project_ball(v, p, R=0.25):
    v = v @ p
    return v * (R / v.norm().clamp_min(R))


def solve(x, z, f, w, target, mode):
    if mode in ["zonly", "privileged_z"]:
        f = z
    p = projection(w["C"]).float() if mode != "free" else torch.eye(192, device="cuda")
    y = target[..., 0].bool()
    tau = 0.01
    weight = T([1, 0.1, 0.1, 0.3])

    def risk(v):
        pred = execute(x, z + f @ v)
        e = pred - target
        a = e - e.mean(1, keepdim=True)
        if mode == "shuffle":
            b = a[::2] - a[1::2].roll(1, 0)
        else:
            b = a[::2] - a[1::2]
        cond = (b.square() * weight).mean() * 0.25
        anchor = (e.square() * weight).mean()
        contrast = (a.square() * weight).mean()
        if mode == "ordinary":
            return anchor + contrast
        r = pred[..., 0]
        # Smooth upper bound on maximum negative score minus minimum positive.
        high = tau * torch.logsumexp((r / tau).masked_fill(y, -1.0e6), 1)
        low = -tau * torch.logsumexp((-r / tau).masked_fill(~y, -1.0e6), 1)
        hinge = tau * torch.nn.functional.softplus((high - low + 0.02) / tau)
        if mode == "margin":
            return hinge.mean()
        if mode == "direct":
            return anchor + contrast + 0.1 * hinge.mean()
        return anchor + contrast + cond + 0.1 * hinge.mean()

    v = torch.zeros_like(p)
    best = v
    bestloss = init = risk(v).item()
    step = 0.08
    lower = 0.0
    active = v
    back = 0
    # Accelerated projected gradient with a majorization check. The gradient gives
    # a global affine minorant of this convex objective on the feasible ball.
    for i in range(160):
        x0 = active.detach().requires_grad_(True)
        loss = risk(x0)
        g = torch.autograd.grad(loss, x0)[0] @ p
        lower = max(lower, float(loss.detach() - (g * active).sum() - 0.25 * g.norm()))
        step = min(step * 1.12, 2.0)
        for _ in range(30):
            u = project_ball(active - step * g, p)
            diff = u - active
            trial = risk(u)
            if (
                trial
                <= loss.detach()
                + (diff * g).sum()
                + diff.square().sum() / (2 * step)
                + 1.0e-7
            ):
                break
            step /= 2
            back += 1
        else:
            raise ArithmeticError("majorizer failed")
        if trial < bestloss:
            best = u
            bestloss = float(trial)
        active = u + (i / (i + 3)) * (u - v)
        v = u
    assert best.norm() <= 0.25001 and bestloss >= lower - 1.0e-5
    drift = float((best @ w["C"].T).abs().max())
    if mode != "free":
        assert drift < 1.0e-5
    return best, dict(
        initial=init,
        final=bestloss,
        dual_lower=lower,
        gap=bestloss - lower,
        drift=drift,
        norm=best.norm().item(),
        backtracks=back,
    )


def fit_update(s):
    t = time.time()
    w, h = restore(s, "B")
    x, z, f = context(s, "fit", "B", w, h)
    raw = np.load(D / "fit.npz")
    target = np.stack([visible(im) for im in raw["aim"]])
    rgb = raw["rgb"]
    delta = rgb - target[:, None, None]
    ang = np.abs(np.angle(np.exp(1j * delta[..., 4])))
    obs = (np.linalg.norm(delta[..., 2:4], axis=3) < 20) & (ang < np.pi / 9)
    weak = np.concatenate(
        [raw["weak"][..., None], delta[..., :2] / 100, obs[..., None]], 3
    )
    truth = weak.copy()
    truth[..., 0] = raw["y"][..., 8]
    # Matched supervision intervention changes only the event labels.
    ans = {}
    updates = {}
    for k in MODES:
        labels = truth if k.startswith("privileged") else weak
        u, r = solve(x, z, f, w, T(labels.reshape(-1, 32, 4)), k)
        updates[k] = u
        ans[k] = r
        print(s, k, r, "elapsed", time.time() - t, flush=True)
    (O / f"{s}_optimization.json").write_text(json.dumps(ans))
    torch.save(updates, D / f"{s}_updates.pt")


@torch.no_grad()
def score(s):
    updates = torch.load(D / f"{s}_updates.pt", weights_only=True)
    output = {}
    for key, kind in [("B", "pool"), ("B", "natural"), ("H", "pool"), ("S", "pool")]:
        w, h = restore(s, key, kind)
        name = key if kind == "pool" else "original"
        for tag in ["natural", "dev", "conflict", "shift", "arm", "tint"]:
            x, z, f = context(s, tag, key, w, h)
            output[name + "_" + tag] = execute(x, z)[..., 0].cpu().numpy()
            if name == "B":
                for mode, v in updates.items():
                    data = z if mode in ("zonly", "privileged_z") else f
                    pred = execute(x, z + data @ v)[..., 0]
                    output[mode + "_" + tag] = pred.cpu().numpy()
    assert all(np.isfinite(v).all() for v in output.values())
    np.savez_compressed(O / f"{s}_scores.npz", **output)
    print(s, "scores", len(output))


if __name__ == "__main__":
    s = int(sys.argv[1])
    setup(f"{s}_{sys.argv[2]}")
    if sys.argv[2] == "fit":
        fit_update(s)
    elif sys.argv[2] == "score":
        score(s)
