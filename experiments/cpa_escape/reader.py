"""Train matched scalar readers. Never use simulator state as input to a policy."""

from .cache import *
from torch import nn
import torch.nn.functional as F

methods = "base mse rank setloss advantage visible fork score prior".split()


def data(k, start, end, menu):
    names = [T / "cache" / f"{k}_{i:03d}.npz" for i in range(start, end)]
    while not all(f.exists() for f in names):
        time.sleep(2)
    inp = [dict(np.load(f)) for f in names]
    out = {}
    ix = list(range(8)) if menu == 0 else [0] + list(range(8, 15))
    for key in ["z", "im", "y", "p", "a", "x", "t"]:
        arr = np.concatenate([v[key] for v in inp])
        if key in ["a", "p", "y", "t"]:
            arr = arr[:, ix]
        out[key] = torch.as_tensor(arr, dtype=torch.float32, device="cuda")
    return out


def combine(*sets):
    return {k: torch.cat([s[k] for s in sets]) for k in sets[0]}


def batch(d, i):
    return {k: x[i] for k, x in d.items()}


class Reader(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.img = nn.Sequential(nn.Linear(768, 48), nn.GELU())
        self.ctx = nn.Sequential(
            nn.Linear(720, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 64)
        )
        self.act = nn.Sequential(nn.Linear(50, 96), nn.GELU(), nn.Linear(96, 64))
        self.pred = nn.Sequential(nn.Linear(192, 96), nn.GELU(), nn.Linear(96, 64))
        self.read = nn.Sequential(
            nn.Linear(64 * 4 + 3, 128), nn.GELU(), nn.Linear(128, 1)
        )
        self.delta = nn.Linear(64, 192)

    def forward(self, z, im, a, p):
        if self.key == "score":
            p = 0 * p
        c = (
            self.img((im - 1) * 4)
            if self.key == "visible"
            else z.new_zeros((len(z), 2, 48))
        )
        e = torch.cat([z, c], -1)
        h = self.ctx(torch.cat([e[:, 0], e[:, 1], e[:, 1] - e[:, 0]], 1))[:, None]
        u = self.act(a.flatten(2) * 4)
        v = self.pred(p - z[:, 1:])
        sq = lambda t: t.square().mean(-1)
        scal = torch.stack(
            [
                sq(p - z[:, 1:]),
                sq(p - z[:, :1]),
                sq(z[:, :1] - z[:, 1:]).expand_as(u[..., 0]),
            ],
            -1,
        )
        f = torch.cat([u, v, h * u, h * v, scal], -1)
        return self.read(f).squeeze(-1), self.delta(h * u)


def feed(net, d):
    return net(d["z"], d["im"], d["a"], d["p"])


def evaluate(net, d):
    return feed(net, d)[0] * 6


def fit(d, key, s):
    torch.manual_seed(s)
    net = Reader(key).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    n = len(d["z"]) // 3
    lim = n // 2 if key == "base" else n
    trace = []
    for step in range(256):
        idx = torch.randint(lim, (32,), device="cuda")
        pairs = n + 2 * torch.randint(lim, (32,), device="cuda")
        v = batch(d, torch.cat([idx, pairs, pairs + 1]))
        y = v["y"]
        u, delta = feed(net, v)
        l = (u - y).square().mean()
        if key == "rank":
            mask = (y[:, :, None] > y[:, None, :]).float()
            l = (
                F.softplus(4 * (u[:, None, :] - u[:, :, None])) * mask
            ).sum() / mask.sum().clamp_min(1)
        if key == "setloss":
            mx = y.amax(1, keepdim=True)
            l = (
                (u + mx - y).amax(1) - u.masked_fill(y < mx, -torch.inf).amax(1)
            ).mean()
        if key == "advantage":
            r = u - y
            l = (r - r[:, :1]).square().mean()
        if key == "fork":
            r = v["p"] + delta - v["t"]
            l = l + 0.2 * (r - r.mean(1, keepdim=True)).square().mean()
        if key == "prior":
            # Recompute a common bank over the first actor's plan and its siblings in a separate archive study.
            # This adaptation measures span on aligned index menus, not identical physical plans.
            e = (u - y)[32:].reshape(-1, 2, 8)
            span = lambda v: v.amax(1) - v.amin(1)
            l = (
                (u[:32] - y[:32]).square().mean()
                + span(e.mean(1)).mean()
                + 0.5 * span(e[:, 0] - e[:, 1]).mean()
            )
        opt.zero_grad(set_to_none=True)
        l.backward()
        g = nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step % 16 == 0 or step == 255:
            trace.append([float(l), float(g)])
    return net.eval(), trace


def loadhead(tag, key):
    m = Reader(key).cuda().eval()
    m.load_state_dict(torch.load(T / "models" / f"{tag}_{key}.pt", weights_only=True))
    return m.requires_grad_(False)


def run(s, menu):
    tag = f"{s}_{menu}"
    mark("train" + tag)
    d = combine(data(0, 0, 64, menu), data(1, 0, 128, menu))
    for key in methods:
        start = time.time()
        m, log = fit(d, key, s)
        out = T / "models" / f"{tag}_{key}.pt"
        torch.save(m.state_dict(), out.with_suffix(".tmp"))
        out.with_suffix(".tmp").replace(out)
        print(key, round(time.time() - start, 2), log[0], log[-1], flush=True)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
