"""No optimizer, physical outcomes used only for diagnostics."""

from .frozen import *
from mh_peira_svreg.margin import common, project, risks, robust, costs
from torch import nn


def T(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def main(s):
    init(s, "audit")
    w = load(s, "head")
    head = nn.Sequential(
        nn.Linear(w["mu"].numel(), 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, 7),
    ).cuda()
    head.load_state_dict(w["model"])
    head.requires_grad_(False)

    def get(k):
        return T(np.load(CACHE / f"{s}_{k}.npz")["z"])

    z = get("B")
    h = get("cls")
    h = (h - h[:256].mean((0, 1))) / h[:256].std((0, 1)).clamp_min(0.01)
    scale = z[:256].std((0, 1)).clamp_min(0.01)
    d = [panel(k) for k in PANELS]
    a = T(np.concatenate([commands(t["actions"]) for t in d]))

    def predict(z):
        src = z[:, :2]
        ctx = torch.cat([z.new_zeros(len(z), 2, 20), src, z[:, 2:3] - src, src * 0], -1)
        x = torch.cat(
            [a[:, None].expand(-1, 2, -1, -1), ctx[:, :, None].expand(-1, -1, 32, -1)],
            -1,
        )
        p = head(((x - w["mu"].cuda()) / w["sd"].cuda()).clamp(-6, 6)).sigmoid()
        return (1 - p[..., 6]) * p[..., 0] + p[..., 6] * p[..., 3]

    y = T(d[0]["labels"][..., 0])
    c = costs(y)

    def loss(v):
        return risks(predict(z + h @ v * scale)[:256], c, 0.05).mean(0)

    v = z.new_zeros(192, 192, requires_grad=True)
    l = loss(v)
    g, b = [torch.autograd.grad(t, v, retain_graph=True)[0] for t in l.unbind()]
    p, t = common(project(g), project(b))
    assert p.norm() > 1e-8
    direction = p / p.norm()
    step = 0.001
    with torch.no_grad():
        before = predict(z)
        delta = -direction * step
        after = loss(delta)
        assert torch.equal((h @ delta)[..., :16], torch.zeros_like(z[..., :16]))
        u = T(
            np.concatenate(
                [np.load(J / f"{k}_truth.npz")["y"][..., 8] for k in PANELS[1:]]
            )
        )
        r = before[256:]
        alt = predict(z[:, [3, 4, 2, 0, 1]])[256:]
        np.savez_compressed(
            OUT / f"{s}_clean.npz",
            matched=r.cpu().numpy(),
            tint=alt.cpu().numpy(),
            weak=np.concatenate([t["labels"][..., 0] for t in d[1:]]),
        )
        j = r.argmax(-1)
        own = u.gather(2, j.unsqueeze(-1)).squeeze(-1)
        flip = u.gather(2, j.flip(1).unsqueeze(-1)).squeeze(-1)
        best = torch.maximum(own.mean(1), flip.mean(1))
        reg = torch.stack([u.amax(-1).mean(1) - best, best - own.mean(1)], 1)
        cert = robust(r, costs(u), 0.01)
        assert (cert >= reg).all()
        summary = dict(
            loss=l.tolist(),
            trial=after.tolist(),
            step=step,
            common_norm=p.norm().item(),
            mixture=t.item(),
            projected_norms=[project(q).norm().item() for q in (g, b)],
            action_rank=torch.linalg.matrix_rank(a - a.mean(1, keepdim=True))
            .float()
            .mean()
            .item(),
            regret=reg.mean(0).tolist(),
            radius=0.01,
            upper=cert.mean(0).tolist(),
            certified_fraction=(cert.sum(1) < 1).float().mean().item(),
            success=own.mean().item(),
            tint_change=(j != alt.argmax(-1)).float().mean().item(),
            tint_success=u.gather(2, alt.argmax(-1, keepdim=True)).mean().item(),
        )
        write(OUT / f"{s}_audit.json", summary)
        print(summary)


if __name__ == "__main__":
    main(int(sys.argv[1]))
