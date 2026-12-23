from .prepare import *
from mh_peira_svreg.conditional_alignment import whiten, scores


class Auxiliary:
    def __init__(self, d):
        self.d = d
        self.mu, self.w, self.coef, self.shift, self.scale = torch.load(
            T / "dict.pt", map_location="cuda", weights_only=True
        )

    @torch.no_grad()
    def inputs(self, x, a, idx):
        f = ((shrink(x) - self.mu) @ self.w).view(len(x), 8, -1)
        hist = design(f[:, :7], a[:, :7])
        ep = torch.tensor(self.d.ep[idx], device=x.device)
        r = channel(a[:, 1:8]) - hist @ self.coef[ep % 5]
        q = torch.cat(
            [torch.ones_like(r[:, :, :1]), (r - self.shift) / (2 * self.scale)], -1
        )
        return f / np.sqrt(f.size(-1)), q, ep

    def __call__(self, x, a, idx, z, arm=None):
        with torch.autocast("cuda", enabled=False):
            vals = scores(
                whiten(z.float()) / np.sqrt(z.size(-1)), *self.inputs(x, a, idx)
            )
            return vals if arm is None else vals[arm]
