"""One-step policy improvement from paired first commitments. No oracle inputs at inference."""

from .collect import *
from .risk import *
from torch import nn

ARMS = "mse rank setloss worst common cpa frozen shuffle state action score fork weighted prior bc smooth conditional".split()


def table(file):
    return {
        k: torch.tensor(v, dtype=torch.float32, device="cuda")
        for k, v in np.load(file).items()
    }


def data(seed):
    p = [table(T / f"pair{j}.npz") for j in (0, 1)]
    pair = {k: torch.cat([v[k] for v in p]) for k in p[0]}
    ex = table(T / f"extra{seed}.npz")
    real = table(T / f"real{seed}.npz")
    return pair, ex, real


class Net(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.vision = nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Linear(128, 48))
        self.phi = nn.Sequential(
            nn.Linear(240 * 3, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 64)
        )
        self.act = nn.Sequential(nn.Linear(50, 96), nn.GELU(), nn.Linear(96, 64))
        self.trans = nn.Sequential(
            nn.Linear(64 * 3, 128), nn.GELU(), nn.Linear(128, 192)
        )
        self.read = nn.Sequential(
            nn.Linear(192 + 64 * 2 + 6, 96), nn.GELU(), nn.Linear(96, 1)
        )
        self.policy = nn.Linear(64, 50)

    def forward(self, z, im, a, pred):
        c = self.vision((im - 1) * 4)
        if self.arm == "frozen":
            c = c * 0
        if self.arm == "action":
            c, z = 0 * c, 0 * z
        both = torch.cat([z, c], -1)
        h = self.phi(torch.cat([both[:, 0], both[:, 1], both[:, 1] - both[:, 0]], -1))
        u = self.act(a.flatten(2) * 4)
        v = h[:, None].expand_as(u)
        delta = self.trans(torch.cat([u, v, u * v], -1))
        if self.arm in ["action", "state", "score"]:
            pred = pred * 0
        p = pred + delta
        # Score-only control sees the same features without successor supervision.
        goal = z[:, 1:]
        x = z[:, :1]

        def sq(t):
            return t.square().mean(-1)

        scal = torch.stack(
            [
                sq(p - goal),
                sq(pred - goal),
                sq(x - goal).expand(u.shape[:2]),
                sq(p - x),
                sq(pred - x),
                sq(delta),
            ],
            -1,
        )
        score = self.read(torch.cat([p - goal, u * v, u, scal], -1)).squeeze(-1)
        policy = self.policy(h).reshape(-1, 25, 2) * 0.2
        if self.arm in ["weighted", "prior", "bc"]:
            score = -(a - policy[:, None]).square().mean((2, 3)) / 0.04
        return score, delta, policy


def batch(d, idx):
    return [d[k][idx] for k in ["z", "im", "a", "pred", "t", "y"]]


def run(seed, arm, sets):
    tag = f"{seed}_{arm}"
    torch.manual_seed(seed)
    pair, ex, real = sets
    m = Net(arm).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    labels = pair["y"].reshape(-1, 2, 16)
    conflict = (labels.amax(-1).amin(1) > 0) & (labels.amin(1).amax(1) == 0)
    cids = torch.where(conflict[:512])[0]
    expert = torch.tensor(
        np.load("runs/visual/data.npz")["a"][:768, 1:6], device="cuda"
    ).reshape(768, 25, 2)
    logs = []
    lam = torch.tensor(1.0, device="cuda")
    start = time.time()
    for step in range(256):
        groups = torch.randint(512, (32,), device="cuda")
        draw = torch.randint(max(len(cids), 1), (32,), device="cuda")
        if arm in ("weighted", "prior") and len(cids):
            groups = cids[draw]
        i = (groups[:, None] * 2 + torch.arange(2, device="cuda")).flatten()
        j = torch.randint(768, (32,), device="cuda")
        z, im, a, p, t, y = batch(pair, i)
        s, d, act = m(z, im, a, p)
        q = y.reshape(-1, 2, 16)
        u = s.reshape(-1, 2, 16)
        r = losses(u, q)
        base = r["mse"].mean()
        A = r["common"].mean()
        B = r["interaction"].mean()
        aux = (p + d - t).square().mean()
        zz, ii, aa, pp, tt, yy = batch(ex, j)
        v, dd, pol = m(zz, ii, aa, pp)
        reg = (v - yy).square().mean()
        aux = aux + (pp + dd - tt).square().mean()
        if arm == "rank":
            main = r["rank"].mean() + losses(v[:, None], yy[:, None])["rank"].mean()
            reg = reg * 0
        elif arm in ["mse", "state", "action", "score", "fork"]:
            main = base
        elif arm in ["weighted", "prior", "bc"]:
            ref = a[torch.arange(64), torch.arange(64) % 2 * 8]
            ix = (
                (a - ref[:, None])
                .square()
                .mean((2, 3))
                .masked_fill(y < 0.5, torch.inf)
                .argmin(1)
            )
            err = (act - a[torch.arange(64), ix]) / 0.2
            main = err.square().mean()
            if arm == "prior":
                main = 0.5 * main + 0.25 * (err[::2] - err[1::2]).square().mean()
            if arm == "bc":
                main = main * 0
            reg = ((pol - expert[j]) / 0.2).square().mean()
        elif arm in ["cpa", "frozen", "shuffle", "smooth", "conditional"]:
            if arm == "shuffle":
                B = terms(u, q.flip(1))[1].mean()
            if arm in ["smooth", "conditional"]:
                # Sensitivity analysis of the maximum over noisy/binary ties.
                gap = (u - q)[:, 0] - (u - q)[:, 1]
                main = base
                if arm == "conditional":
                    main = base + 0.25 * gap.var(1, correction=0).mean()
            else:
                main = A + lam * B
        else:
            main = r[arm].mean()
        if arm == "fork":
            h = p + d - t
            aux = aux + (h - h.mean(1, keepdim=True)).square().mean()
        if arm in ["score", "action", "weighted", "prior", "bc"]:
            aux = aux * 0
        loss = main + reg + 0.2 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lam = (lam + 0.025 * (B.detach() - 0.55)).clamp(0, 4)
        if step % 16 == 0 or step == 255:
            logs.append(
                torch.stack(
                    [
                        loss.detach(),
                        A.detach(),
                        B.detach(),
                        reg.detach(),
                        aux.detach(),
                        norm,
                        lam,
                    ]
                )
            )
    m.eval()
    result = {}
    with torch.no_grad():
        for name, tab, startidx in [
            ("paired", pair, 1024),
            ("expert", ex, 768),
            ("real", real, 0),
        ]:
            out = []
            for j in range(startidx, len(tab["y"]), 96):
                z, im, a, p, t, y = batch(tab, slice(j, j + 96))
                s, d, act = m(z, im, a, p)
                err = p + d - t
                out.append(
                    (
                        s.cpu().numpy(),
                        act.cpu().numpy(),
                        err.square().mean(-1).cpu().numpy(),
                        (err - err.mean(1, keepdim=True))
                        .square()
                        .mean(-1)
                        .cpu()
                        .numpy(),
                    )
                )
            for key, values in zip(["s", "policy", "err", "center"], zip(*out)):
                result[name + key] = np.concatenate(values)
    torch.save(m.state_dict(), T / "models" / f"{tag}.pt")
    np.savez_compressed(
        T / "runs" / f"{tag}.npz",
        log=torch.stack(logs).cpu().numpy(),
        seconds=time.time() - start,
        **result,
    )
    print(tag, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    seed, worker = map(int, sys.argv[1:])
    device(f"fit{seed}_{worker}")
    while not (T / f"extra{seed}.npz").exists():
        time.sleep(2)
    sets = data(seed)
    for k in ARMS[worker::2]:
        if not (T / "runs" / f"{seed}_{k}.npz").exists():
            run(seed, k, sets)
