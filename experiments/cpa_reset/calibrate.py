from .aux import *
from torch.utils.checkpoint import checkpoint
from types import SimpleNamespace


def compact_encoder(m):
    # Recompute the independent ViT rows to fit alongside two full host runs.
    original = m.encoder.forward

    def compact(x, **kw):
        def feat(t):
            return original(t, **kw).last_hidden_state[:, :1].contiguous()

        return SimpleNamespace(
            last_hidden_state=torch.cat(
                [checkpoint(feat, t, use_reentrant=False) for t in x.split(256)]
            )
        )

    m.encoder.forward = compact


def calibrate():
    receive("calibration")
    torch.cuda.set_per_process_memory_fraction(0.26)
    d = Data()
    m = model(9500)
    reg = regularizer()
    aux = Auxiliary(d)
    compact_encoder(m)
    params = [p for p in m.encoder.parameters() if p.requires_grad]
    rng = np.random.default_rng(9500)
    ratios = []
    start = time.time()
    for step in range(64):
        x, a, idx = get(batch(d, rng.choice(d.index, 256, replace=False)))
        loss, z, _ = task(m, reg, x, a, step, 9500)
        vals = aux(x, a, idx, z)

        def norm(v):
            grads = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
            return float(
                torch.stack([p.square().sum() for p in grads if p is not None])
                .sum()
                .sqrt()
            )

        h = norm(loss)
        norms = [norm(v) for v in vals.values()]
        assert np.isfinite([h, *norms]).all() and min(norms) > 1e-10 and h > 0
        ratios.append([0.1 * h / v for v in norms])
        print(
            step,
            h,
            norms,
            [float(s.detach()) for s in vals.values()],
            torch.cuda.max_memory_allocated() / 1e9,
            time.time() - start,
        )
        del vals, z, loss, x
    tau = dict(zip(["J", "S", "forward"], np.median(ratios, 0).tolist()))
    (T / "tau.json").write_text(json.dumps(tau))
    print(tau)


if __name__ == "__main__":
    calibrate()
