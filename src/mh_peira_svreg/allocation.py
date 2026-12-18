"""Capacity-limited deflation. All maps have a leading independent replica axis."""

import torch
from .residual_projection import full_rank_basis
from .mh_peira import second_moments


class Slots:
    """Fixed latent and observation projectors, including heterogeneous ranks."""

    @torch.no_grad()
    def __init__(self, x, history, teacher, axes):
        x, teacher, axes = x.double(), teacher.double(), axes.double()
        self.teacher = teacher
        s, n = second_moments(x, 1)
        a, b = (v.flatten(1, 2) for v in (x[:, :, :-1], x[:, :, 1:]))
        q, _ = full_rank_basis(history.double())
        ab = (q.mT @ a).mT @ (q.mT @ b)
        self.sc = s - (ab + ab.mT) / a.size(1)
        self.s, self.n = s, n
        self.free = torch.eye(
            axes.size(-1), device=x.device, dtype=x.dtype
        ) - axes @ torch.linalg.pinv(axes)
        u = teacher @ axes
        self.target = u
        self.project = (
            torch.eye(x.size(-1), device=x.device, dtype=x.dtype)
            - u @ torch.linalg.pinv(u.mT @ n @ u) @ u.mT @ n
        )
        self.rank = torch.linalg.matrix_rank(u)
        self.eig = {}
        # Work in N-whitened coordinates. The trailing left singular vectors
        # span the allowed subspace even if some selected columns are zero.
        L = torch.linalg.cholesky(n)
        ortho = torch.linalg.svd(L.mT @ u, full_matrices=True).U
        basis = torch.linalg.solve_triangular(L.mT, ortho, upper=True)
        for label, c in (("cpa", self.sc), ("h1", s)):
            g = basis.mT @ c @ basis
            keep = (
                torch.arange(g.size(-1), device=x.device)[None, :] >= self.rank[:, None]
            )
            g = g * keep[:, None] * keep[:, :, None] - 2 * torch.diag_embed(
                (~keep).double()
            )
            self.eig[label] = torch.linalg.eigvalsh(g)[:, -2:]

    def exact(self, w):
        return (self.teacher + (w.double() - self.teacher) @ self.free).to(w)

    def residual(self, w):
        return (self.project @ w.double() @ self.free).to(w)

    @torch.no_grad()
    def diagnostics(self, w):
        r = self.residual(w.double())
        n = r.mT @ self.n @ r
        var = n.diagonal(dim1=-2, dim2=-1).sum(1)
        out = dict(
            res_var=var / 2, res_rank=torch.linalg.matrix_rank(n, atol=1e-9, rtol=1e-7)
        )
        for label, c in (("cpa", self.sc), ("h1", self.s)):
            out[label + "_rho"] = (r.mT @ c @ r).diagonal(dim1=-2, dim2=-1).sum(
                1
            ) / var.clamp_min(1e-15)
            out[label + "_top"] = self.eig[label][:, 1]
            out[label + "_gap"] = self.eig[label][:, 1] - self.eig[label][:, 0]
        return out


class CrossFit:
    """Swap disjoint halves. Use decoder zero, including its mean, for deployment."""

    def __init__(self, x, target, eps):
        from .preservation import Preservation

        if not 0 < eps <= 0.03:
            raise ValueError("invalid budget")
        self.folds = [
            Preservation(z, target, eps) for z in (x, x.roll(x.size(1) // 2, 1))
        ]
        self.eps = eps
        self.dual = x.new_zeros(len(x), dtype=torch.double)

    def errors(self, w):
        from .preservation import spectral_error

        out = []
        for f in self.folds:
            r = f.residual_map(w.double())
            out.append(spectral_error(r.mT @ f.score @ r))
        return torch.stack(out, 1)

    def penalty(self, err):
        excess = err.max(1).values - self.eps
        return self.dual.clone() * excess + 0.5 * excess.relu().square()

    @torch.no_grad()
    def update(self, err):
        self.dual.add_(0.02 * (err.max(1).values - self.eps)).clamp_(0, 0.5)


def choose(mask, a, b):
    return torch.where(mask.reshape(-1, *([1] * (a.ndim - 1))), a, b)


class CheckedAdam:
    """Stage Adam proposals. Commit parameters, moments and clocks independently."""

    def __init__(self, m, opt, guard):
        self.params = list(m.parameters())
        assert self.params[0] is m.encoder and len(opt.param_groups) == 1
        self.guard = guard
        self.lr = opt.param_groups[0]["lr"]
        self.mom = [
            (opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]) for p in self.params
        ]
        self.age = m.encoder.new_full(
            (len(m.encoder),), float(opt.state[m.encoder]["step"])
        )
        self.stats = m.encoder.new_zeros((len(m.encoder), 6), dtype=torch.double)
        with torch.no_grad():
            if not (guard.errors(m.encoder.mT) <= guard.eps).all():
                raise ValueError("infeasible initial checkpoint")

    def project(self, delta):
        enc = self.params[0]
        err = self.guard.errors(enc.mT)
        d = delta.double()
        grads = [
            torch.autograd.grad(e.sum(), enc, retain_graph=i == 0)[0].double()
            for i, e in enumerate(err.unbind(1))
        ]
        # Two sweeps over the fold halfspaces with a small inward safety buffer.
        for _ in range(2):
            for i, g in enumerate(grads):
                allowed = self.guard.eps * 0.98 - err.detach()[:, i]
                outward = ((g * d).sum((1, 2)) - allowed).relu()
                d = (
                    d
                    - (outward / g.square().sum((1, 2)).clamp_min(1e-20))[:, None, None]
                    * g
                )
        return d.to(delta), err.detach()

    @torch.no_grad()
    def step(self, max_halves=12):
        age = self.age + 1
        moves = []
        states = []
        for p, (m, v) in zip(self.params, self.mom):
            b = m.lerp(p.grad, 0.1)
            c = v.mul(0.999).addcmul_(p.grad, p.grad, value=0.001)
            shape = (-1,) + (1,) * (p.ndim - 1)
            move = (
                -self.lr
                * b
                / (1 - 0.9**age).view(shape)
                / ((c / (1 - 0.999**age).view(shape)).sqrt() + 1e-8)
            )
            moves.append(move)
            states.append((b, c))
        norm = moves[0].flatten(1).norm(dim=1)
        with torch.enable_grad():
            d, old = self.project(moves[0])
        changed = (d - moves[0]).flatten(1).norm(dim=1) > 1e-8
        moves[0] = d
        p = self.params[0]
        scale = torch.ones_like(age)
        for j in range(max_halves + 1):
            err = self.guard.errors((p + scale[:, None, None] * d).mT)
            ok = (err <= self.guard.eps).all(1)
            if j == 0:
                first = ok
            if ok.all() or j == max_halves:
                break
            scale = torch.where(ok, scale, scale * 0.5)
        scale = torch.where(ok, scale, 0.0)
        for p, delta, (m, v), (b, c) in zip(self.params, moves, self.mom, states):
            p.copy_(choose(ok, p + delta * scale.view(-1, *([1] * (p.ndim - 1))), p))
            m.copy_(choose(ok, b, m))
            v.copy_(choose(ok, c, v))
        self.age.copy_(torch.where(ok, age, self.age))
        accepted = choose(ok, err, old).amax(1)
        self.stats[:, :5] += torch.stack(
            (
                changed,
                ~first,
                ~ok,
                scale,
                scale * d.flatten(1).norm(dim=1) / norm.clamp_min(1e-20),
            ),
            1,
        )
        self.stats[:, 5] = torch.maximum(self.stats[:, 5], accepted)
        return ok
