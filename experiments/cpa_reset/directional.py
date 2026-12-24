"""Local gradient-field diagnostic. Use held-out probe directions on frozen hosts."""

from .aux import *
from torch.nn.functional import normalize
import csv


def run():
    receive("directional")
    torch.cuda.set_per_process_memory_fraction(0.22)
    d = Data()
    aux = Auxiliary(d)
    tau = json.loads((T / "tau.json").read_text())["S"]
    rng = np.random.default_rng(9586)
    ix = d.offset[d.probe] + rng.integers(d.l[d.probe] - 39)
    s = torch.tensor(d.x[ix, :4], device="cuda").float()
    s = (s - s.mean(0)) / s.std(0)
    batches = [rng.choice(d.index, 128, replace=False) for _ in range(3)]
    rows = []
    for seed in [9501, 9502, 9503]:
        m = model(seed).eval().requires_grad_(False)
        saved = T / f"models/{seed}_host_normal/resume.pt"
        state = torch.load(saved, map_location="cpu", weights_only=False)
        m.load_state_dict(state["m"])
        layer = m.projector.net[-1]
        w = layer.weight
        X = []
        hook = layer.register_forward_pre_hook(
            lambda mod, args: X.append(args[0].detach())
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for part in np.array_split(ix, 8):
                m.encode(
                    dict(pixels=pix(torch.tensor(d.read(part), device="cuda"))[:, None])
                )
        hook.remove()
        h = torch.cat(X).float()
        basis = torch.linalg.qr((h - h.mean(0)).T @ s).Q
        base = w.detach().clone()
        w.requires_grad_(True)
        for trial, ii in enumerate(batches):
            x, act, idx = get(batch(d, ii))
            reg = regularizer()

            def fields(mat):
                with torch.no_grad():
                    w.copy_(mat)
                host, z, _ = task(m, reg, x, act, trial, seed)
                exposed = -aux(x, act, idx, z, "S") * tau
                return [
                    torch.autograd.grad(v, w, retain_graph=True)[0].detach()
                    for v in (host, exposed)
                ]

            g = fields(base)
            for label, a, b in [
                ("arm_block", 0, 2),
                ("arm_arm", 0, 1),
                ("block_arm", 2, 0),
            ]:
                src = basis[:, a]
                dest = basis[:, b]
                direction = (base @ src)[:, None] * dest[None, :]
                # An additive rank-one tangent, orthogonal in input space.
                direction = direction / direction.norm() * base.norm()
                if label == "arm_block":
                    assert torch.abs(src @ dest) < 1e-5
                for eps in [0.003, 0.01]:
                    plus = fields(base + eps * direction)
                    minus = fields(base - eps * direction)
                    for kind, v, u, l in zip(["host", "S"], g, plus, minus):
                        dot = lambda t: float((direction * t).sum())
                        rows.append(
                            [
                                seed,
                                trial,
                                label,
                                eps,
                                kind,
                                float(v.norm()),
                                dot(v),
                                dot((u - l) / (2 * eps)),
                                float((u - l).norm() / (2 * eps)),
                            ]
                        )
            with torch.no_grad():
                w.copy_(base)
            print(seed, trial, len(rows))
    with open(T / "directional.csv", "w") as fp:
        wr = csv.writer(fp)
        wr.writerow(
            "seed batch direction epsilon objective norm gradient directional_jacobian jvp_norm".split()
        )
        wr.writerows(rows)


if __name__ == "__main__":
    run()
