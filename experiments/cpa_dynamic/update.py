"""Isolated extension of the frozen timing runner with centered action supervision."""

from .common import *
from experiments.cpa_timing.core import lr, pilot_terms, pilot_predict


class Candidate(Runner):
    supervise = False

    def update(self, images=None, monitor=False):
        i = self.i
        self.model.train()
        for group in self.opt.param_groups:
            group["lr"] = lr(i)
        self.opt.zero_grad(set_to_none=True)
        img, act = self.b.batch(self.batch(i), images)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.model.encode({"pixels": img})["emb"]
            pred = pilot_predict(self.model, z, act)
        z = z.float()
        base, _, vals = pilot_terms(z, pred, self.floor, None, self.seed * 1000000 + i)
        metric = {}
        if self.supervise:
            weak = self.targets.loss(self)
            base = base + 0.03 * weak
            metric["weak"] = weak.detach()
        total = base
        cmp = None
        if self.aux is not None:
            u = act[:, :7].reshape(len(act), 7, 5, 2).mean(2)
            h = torch.cat([u[:, :-2], u[:, 1:-1]], -1)[None]
            if self.k == "X":
                h = h.roll(1, 1)
            aux = self.aux(z[None, :, 2:], h).sum()
            total = base + 0.003 * aux
            metric["aux"] = aux.detach()
            if self.ref is not None:
                ref = self.ref(z[None, :, 2:], h).sum()
                delta = torch.autograd.grad(0.003 * (aux - ref), z, retain_graph=True)[
                    0
                ]
                metric["dz"] = delta.norm()
                metric["ref"] = ref.detach()
                params = [p for p in self.model.parameters() if p.requires_grad]
                cmp = torch.autograd.grad(
                    base + 0.003 * ref, params, retain_graph=True, allow_unused=True
                )
            if monitor:
                metric["condition"] = torch.linalg.cond(
                    self.aux.noise[0, 0].double()
                    + 0.1 * torch.eye(192, device=z.device, dtype=torch.double)
                )
                metric["gb"] = torch.autograd.grad(base, z, retain_graph=True)[0].norm()
                metric["ga"] = torch.autograd.grad(0.003 * aux, z, retain_graph=True)[
                    0
                ].norm()
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 1.0, error_if_nonfinite=True
        )
        if cmp is not None:
            norm0 = torch.stack([g.norm() for g in cmp if g is not None]).norm()
            scale = (1 / (norm0 + 1e-6)).clamp(max=1)
            diffs = []
            for p, g in zip(params, cmp):
                if g is None and p.grad is None:
                    continue
                diffs.append(
                    (
                        (p.grad if p.grad is not None else 0)
                        - (scale * g if g is not None else 0)
                    ).norm()
                )
            metric["clip_delta"] = torch.stack(diffs).norm()
            metric["h1_norm"] = norm0
        self.opt.step()
        self.i += 1
        row = {
            k: float(v.detach())
            for k, v in dict(loss=total, norm=norm, **vals, **metric).items()
        }
        row.update(step=self.i, lr=lr(i))
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError(row)
        self.logs.append(row)
        return row
