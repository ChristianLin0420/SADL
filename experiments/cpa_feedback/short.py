"""Shared-architecture short-horizon objective controls, without actor."""

from .exposure import *
from mh_peira_svreg import MHPEIRALoss, SVRegLoss


def run(arm):
    tag = "short_" + arm
    receipt(tag)
    torch.manual_seed(4351)
    cfg = json.loads((C / "lewm/single_task/seed3072/pusht/config.json").read_text())
    model = instantiate(cfg).cuda().train()
    data, train, t, X = setup()
    gate = torch.nn.Parameter(torch.full((192,), 0.1, device="cuda"))
    sv = SVRegLoss(128)
    peira = MHPEIRALoss(192, horizons=(1,), total_steps=128).cuda()
    sig = SIGReg(knots=17, num_proj=1024).cuda()
    opt = torch.optim.AdamW([*model.parameters(), gate], lr=1.0e-4, weight_decay=0.001)
    logs = []
    start = time.time()
    for i in range(256):
        torch.manual_seed(435100 + i)
        idx = np.random.default_rng(435100 + i).choice(1024, 32, replace=False)
        x = pix(train[idx].flatten(0, 1)).reshape(-1, 8, 3, 224, 224)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.encode(dict(pixels=x))["emb"]
            out = pilot_predict(model, z, t[idx]).float()
        z = z.float()
        if arm == "slow":
            out = z[:, :-1] + out * gate
        pred = (out - z[:, 1:]).square().mean()
        b = z[:, :, -24:]
        slow = b.diff(dim=1).square().mean() / (
            2 * b.var((0, 1), correction=0).mean().clamp_min(1e-7)
        )
        r = 0.015 * sig(z.transpose(0, 1)) if arm == "sig" else 100 * sv(z)
        loss = pred + r
        if arm == "slow":
            loss = loss + 0.01 * slow
        if arm == "h1" and i < 128:
            loss = loss + 0.003 * peira(z)["loss"]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        logs.append(
            [
                pred.item(),
                r.item(),
                slow.item(),
                gate.mean().item(),
                norm.item(),
                time.time() - start,
            ]
        )
        if i % 32 == 0:
            print(arm, i, logs[-1], flush=True)
    torch.save(dict(model=model.state_dict(), gate=gate.detach()), R / f"{tag}.pt")
    np.save(D / f"{tag}.npy", logs)
    probe(model, data, X, tag)


if __name__ == "__main__":
    run(sys.argv[1])
