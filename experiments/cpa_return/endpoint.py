"""Attribution checks only. Train the two locked objectives with no score bypass."""

from . import fit
from .fit import *


class Restricted(Net):
    def forward(self, z, im, a, pred):
        c = self.vision((im - 1) * 4)
        both = torch.cat([z, c], -1)
        # Only the current context and candidate enter the transition.
        h = self.phi(torch.cat([both[:, 0], both[:, 0] * 0, both[:, 0] * 0], -1))
        u = self.act(a.flatten(2) * 4)
        v = h[:, None].expand_as(u)
        d = self.trans(torch.cat([u, v, u * v], -1))
        diff = pred + d - z[:, 1:]
        s = self.read(F.pad(diff, (0, 134))).squeeze(-1)
        return s, d, self.policy(h).reshape(-1, 25, 2) * 0.2


if __name__ == "__main__":
    s = int(sys.argv[1])
    device(f"endpoint{s}")
    fit.Net = Restricted
    sets = data(s)
    dest = T / "endpoint"
    dest.mkdir(exist_ok=True)
    for p in ["runs", "models"]:
        (dest / p).mkdir(exist_ok=True)
    fit.T = dest
    for a in ["mse", "cpa"]:
        fit.run(s, a, sets)
