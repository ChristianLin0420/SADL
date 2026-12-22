"""Frozen-feature comparison under equal effective local capacity."""

from .common import *
from experiments.cpa_capacity.cert import projection, restore, design, phi, T
from experiments.cpa_decision.tasks import visible
import sys

names = "ordinary direct old_global old_context scene_global scene_context generic zonly free shuffle enriched physical rankonly".split()


def wait_for(path):
    for _ in range(2400):
        if path.exists():
            return
        time.sleep(2)
    raise TimeoutError(path)


def data(s, tag, w, head, k="B"):
    path = D / f"{s}_{tag}.npz"
    wait_for(path)
    with np.load(path) as batch:
        xx = T(batch[k])
        f = (T(batch["f"][:, :-1]) - w["hmu"]) / w["hsd"] if k == "B" else None
    g = xx[:, -1]
    raw = np.load(D / f"{tag}.npz")
    ctx = (
        T(raw["context"])
        if tag == "natural"
        else torch.zeros(len(g), 10, 2, device="cuda")
    )
    a = phi(design(raw["actions"], g, ctx.cpu().numpy()), w, head)
    z = (xx[:, :-1] - w["center"]) / w["scale"]
    return a, z, f, (g - w["center"]) / w["scale"], ctx.flatten(1)


def make_context(goal, hist, basis):
    psi = torch.cat([(goal - basis["mean"]) @ basis["pc"], hist / 20**0.5], 1)
    psi = psi / psi.norm(dim=1, keepdim=True).clamp_min(1.0e-10)
    assert (psi.norm(dim=1) - 1).abs().max() < 1.0e-5
    return psi[
        :, :8
    ]  # Remaining coefficients are zero since every fit history is zero.


def matrix(z, f, psi):
    m = len(names)
    gate = psi.expand(m, -1, -1).clone()
    for i, name in enumerate(names):
        if name in ["old_global", "ordinary", "direct", "scene_global"]:
            gate[i] = 0
        if name == "shuffle":
            gate[i] = psi.roll(1, 0)
    # 'shuffle' is only used in training, evaluation gets the true context.
    feature = f.expand(m, -1, -1, -1).clone()
    feature[names.index("zonly")] = z
    return torch.cat(
        [feature[:, :, :, None], gate[:, :, None, :, None] * feature[:, :, :, None]], 3
    ).flatten(3)


def output(mat, source, z, a):
    m, n, b, _ = source.shape
    u = source.flatten(1, 2) @ mat.flatten(1, 2)
    u = u.view(m, n, b, 192) + z
    return (
        u.transpose(0, 1).reshape(n, m * b, 192)
        @ a[..., 1:].flatten(1, 2).transpose(1, 2)
    ).reshape(n, m, b, 32, 4).transpose(0, 1) + a[None, :, None, :, :, 0]


def targets():
    raw = np.load(D / "fit.npz")
    delta = raw["rgb"] - np.stack([visible(im) for im in raw["aim"]])[:, None, None]
    obj = (np.linalg.norm(delta[..., 2:4], axis=-1) < 20) & (
        np.abs(np.angle(np.exp(1j * delta[..., 4]))) < np.pi / 9
    )
    t = T(
        np.concatenate(
            (raw["weak"][..., None], delta[..., :2] / 100, obj[..., None]), -1
        )
    )
    v = t.expand(len(names), -1, -1, -1, -1).clone()
    v[names.index("physical"), ..., 0] = T(raw["y"][..., 8])
    return v


def objective(a, z, X, y):
    m, n = y.shape[:2]
    pos = y[..., 0].bool()
    valid = pos.any(-1) & (~pos).any(-1)
    enrich = pos[0].any(-1).all(-1) & ~pos[0].all(-2).any(-1)
    weight = torch.ones(m, n, device="cuda")
    weight[names.index("enriched")] += 3 * enrich
    weight /= weight.sum(1, keepdim=True)
    active = lambda keys: T([int(k in keys.split()) for k in names])[:, None]
    cond = 1 - active("ordinary direct generic rankonly")
    old = active("direct old_global old_context")
    new = 1 - old - active("ordinary")
    pred = 1 - active("rankonly")
    w = T([1, 0.1, 0.1, 0.3])

    def risk(mat):
        scores = output(mat, X, z, a)
        diff = scores - y
        cent = diff - diff.mean(3, keepdim=True)
        l = ((diff.square() + cent.square()) * w).mean((2, 3, 4))
        c = ((cent[:, :, 0] - cent[:, :, 1]).square() * w).mean((2, 3)) * 0.25
        r = scores[..., 0]
        neg = r.masked_fill(pos, -10000.0)
        worst = 0.01 * torch.logsumexp(neg / 0.01, -1) + 0.01 * torch.logsumexp(
            (-r).masked_fill(~pos, -10000.0) / 0.01, -1
        )
        all_loss = (
            0.01 * torch.nn.functional.softplus((worst + 0.02) / 0.01) * valid
        ).mean(2)
        # At the current winner the gradient is the gradient of the tight
        # fixed-winner upper bound. Re-assignment can only improve a trial.
        win = r.masked_fill(~pos, -10000.0).max(-1).values
        violation = (neg - win[..., None] + 0.03).masked_fill(
            ~valid[..., None], -10000.0
        )
        scene = 0.003 * torch.nn.functional.softplus(
            torch.logsumexp(violation.flatten(2) / 0.003, 2)
        )
        return (
            (pred * l + cond * c + 0.1 * (old * all_loss + new * scene)) * weight
        ).sum(1)

    return risk


def fit(s):
    w, h = restore(s, "B")
    a, z, f, g, ctx = data(s, "fit", w, h)
    assert ctx.abs().max() == 0
    mean = g.mean(0)
    pc = (
        torch.linalg.eigh((g - mean).double().T @ (g - mean).double())
        .eigenvectors[:, -8:]
        .float()
    )
    basis = dict(mean=mean, pc=pc)
    psi = make_context(g, ctx, basis)
    X = matrix(z, f, psi)
    m = len(names)
    p = projection(w["C"]).float().expand(m, 1, -1, -1).clone()
    p[names.index("free")] = torch.eye(192, device="cuda")
    fun = objective(a, z, X, targets())
    v = torch.zeros(m, 9, 192, 192, device="cuda")
    lr = torch.ones(m, device="cuda") * 0.5
    hist = [fun(v).detach()]
    start = time.time()
    for i in range(160):
        x = v.detach().requires_grad_(True)
        loss = fun(x)
        grad = torch.autograd.grad(loss.sum(), x)[0] @ p
        lr = (lr * 1.15).clamp_max(8.0)
        for _ in range(32):
            u = project(v - lr[:, None, None, None] * grad)
            trial = fun(u)
            ok = trial <= hist[-1] + 1.0e-9
            if ok.all():
                break
            lr = torch.where(ok, lr, lr * 0.5)
        v = torch.where(ok[:, None, None, None], u, v)
        hist.append(torch.where(ok, trial, hist[-1]))
        if i % 40 == 0:
            print(s, i, time.time() - start, hist[-1].cpu().tolist(), flush=True)
    hist = torch.stack(hist).cpu().numpy()
    assert np.diff(hist, axis=0).max() <= 1.1e-9 and np.isfinite(hist).all()
    drift = (v @ w["C"].T).abs().flatten(1).amax(1)
    norms = torch.stack(
        [v[:, 0].flatten(1).norm(dim=1), v[:, 1:].flatten(1).norm(dim=1)], 1
    )
    assert (
        norms.sum(1).max() <= 0.25001
        and max(j for k, j in zip(names, drift.tolist()) if k != "free") < 1e-5
    )
    torch.save(dict(v=v, **basis), D / f"{s}_params.pt")
    np.savez_compressed(
        O / f"{s}_fit.npz",
        names=names,
        hist=hist,
        drift=drift.cpu().numpy(),
        norms=norms.cpu().numpy(),
        lr=lr.cpu().numpy(),
        seconds=time.time() - start,
        peak=torch.cuda.max_memory_allocated(),
    )
    print("trained", s, flush=True)


@torch.no_grad()
def score(s, tag):
    params = torch.load(D / f"{s}_params.pt", weights_only=True)
    out = {}
    for k in "BHS":
        w, h = restore(s, k)
        a, z, f, g, ctx = data(s, tag, w, h, k)
        base = (z @ a[:, :, 0, 1:].transpose(1, 2)) + a[:, None, :, 0, 0]
        out[k] = base.cpu().numpy()
        if k != "B":
            continue
        psi = make_context(g, ctx, params)
        X = matrix(z, f, psi)
        X[names.index("shuffle")] = X[names.index("scene_context")]
        y = output(params["v"], X, z, a)[..., 0]
        # Independently evaluate each trained effective matrix in float64.
        audit = []
        for i, name in enumerate(names):
            v = params["v"][i].double()
            eff = v[0] + (psi.double() @ v[1:].flatten(1)).reshape(-1, 192, 192)
            norm = eff.flatten(1).norm(dim=1).max().item()
            assert norm < 0.25001
            inp = z if name == "zonly" else f
            check = (
                (z.double() + inp.double() @ eff)
                @ a[:, :, 0, 1:].double().transpose(1, 2)
            ) + a[:, None, :, 0, 0].double()
            diff = (check - y[i]).abs().max().item()
            mismatch = (check.argmax(-1) != y[i].argmax(-1)).sum().item()
            assert diff < 1.0e-5
            audit.append([norm, diff, mismatch])
            out[name] = y[i].cpu().numpy()
        out["audit"] = np.array(audit)
    np.savez_compressed(O / f"{s}_{tag}.npz", **out)
    print(s, tag, "done", flush=True)


if __name__ == "__main__":
    s = int(sys.argv[1])
    setup(f"model{s}")
    if not (O / f"{s}_fit.npz").exists():
        fit(s)
    for tag in ["dev", "natural", "paired", "conflict"]:
        if not (O / f"{s}_{tag}.npz").exists():
            score(s, tag)
