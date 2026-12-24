"""Controlled observations, width-limited linear prediction and exact candidate returns."""

from .collect import *
from .direction import solve, atom, payoff, check
import csv

cases = [
    "linear",
    "contact",
    "multiple",
    "shared",
    "distractor",
    "history",
    "hidden",
    "four",
    "conflict",
    "nonlinear",
]


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1)


def sim(case, seed, r, K):
    torch.manual_seed(8041 + seed)
    rand = lambda *d: torch.randn(*d, device="cuda", dtype=torch.float64)
    m = 4 if case == "four" else 2

    # Each row is an independent scene group. Matched offsets vary a single coordinate.
    def gen(n, pair):
        arm = rand(n, 1).expand(n, m)
        goal = rand(n, 1).expand(n, m) * 0.6
        o = (
            0.6 * rand(n, 1) + torch.linspace(-0.85, 0.85, m, device="cuda")[None]
            if pair
            else rand(n, m)
        )
        noise = rand(n, m, r - 2)
        if case != "distractor":
            noise = noise * 0.15
        if case == "history":
            oobs = 0 * o
            hist = o
        elif case == "hidden":
            oobs = 0 * o
            hist = 0 * o
        else:
            oobs = o
            hist = 0 * o
        h = torch.cat([arm[..., None], oobs[..., None], hist[..., None], noise], -1)
        phi = unit(h)
        u = torch.linspace(-1, 1, K, device="cuda", dtype=torch.float64)
        base = 0.45 * arm - goal
        if case == "shared":
            o = 0 * o
        scale = torch.ones_like(o)
        if case == "contact":
            scale = ((arm - o).abs() < 1.2).double()
        if case == "nonlinear":
            scale = 0.7 + torch.sin(arm) * 0.45
        effect = o if case != "conflict" or pair else -o
        error = (base + effect)[..., None] + scale[..., None] * u
        y = (
            (error.abs() < 0.62).double()
            if case == "multiple"
            else torch.exp(-2 * error.square())
        )
        # Acquired coordinate 1 is suppressed in the locked code. Coordinate 0 is protected.
        b = -(base[..., None] + u).square() * (3 if seed % 2 else 0.8)
        d = torch.zeros(n, m, K, r, device="cuda", dtype=y.dtype)
        d[..., 0] = -u
        d[..., 1] = -u
        if r > 2:
            d[..., 2] = 0.4 * u.square()
        d = unit(d)
        d[..., 0] = 0
        return phi, b, d, y, oobs + hist if case != "hidden" else o, arm

    nat = gen(256, False)
    pair = gen(256, True)
    test = gen(256, True)
    regular = gen(256, False)

    def mat(data, swap=False):
        phi, b, d, y, *_ = data
        p = b.softmax(-1)
        g = (d * (p * (y - (p * y).sum(-1, keepdim=True)))[..., None]).sum(-2)
        if swap:
            phi = phi.roll(1, 1)
        return (g.flatten(0, 1).T @ phi.flatten(0, 1) / (len(b) * m)).cpu().numpy()

    A = mat(nat)
    B = mat(pair)
    C = mat(pair, True)
    G = np.stack([A, B, (B - C) / 2])
    h, info = solve(G, tol=1.0e-6)

    def ridge():
        x, b, d, y, *_ = pair
        f = (d[..., None] * x[..., None, None, :]).flatten(-2).reshape(-1, r * (r + 1))
        t = (y - y.mean(-1, keepdim=True)).reshape(-1)
        w = torch.linalg.solve(
            f.T @ f + 0.05 * torch.eye(f.shape[1], device="cuda"), f.T @ t
        ).reshape(r, -1)
        return (
            (w / torch.linalg.matrix_norm(w, ord="nuc").clamp_min(1e-9)).cpu().numpy()
        )

    single = atom(A + B)[0]
    sh = atom(C)[0]
    methods = {
        "locked": h * 0,
        "ordinary": single,
        "mse": ridge(),
        "shuffle": sh,
        "cpa": h,
        "bound_step": h * max(info["lower"], 0),
    }
    # Full-information reference can use an actually measured object except in hidden.
    teacher = np.zeros_like(h)
    teacher[1, 2 if case == "history" else 1] = 1
    methods["input"] = teacher

    def assess(data):
        x, b, d, y, o, arm = data
        W = torch.tensor(np.stack(list(methods.values())), device="cuda")
        change = x.flatten(0, 1) @ W.mT
        assert change[..., 0].abs().max() < 1e-8
        val = b[None] + (change.reshape(len(W), -1, m, 1, r) * d[None]).sum(-1)
        greedy = y.expand_as(val).gather(-1, val.argmax(-1, keepdim=True)).squeeze(-1)
        soft = (val.softmax(-1) * y).sum(-1)
        obj = change[..., 1]
        actual = o.flatten()
        obs = (obj * actual).mean(1).square() / (
            (actual**2).mean() * (obj**2).mean(1)
        ).clamp_min(1e-12)
        return (
            torch.stack(
                [
                    greedy.mean((1, 2)),
                    soft.mean((1, 2)),
                    (y.max(-1).values - greedy).mean((1, 2)),
                    obs,
                ],
                1,
            )
            .cpu()
            .numpy()
        )

    t = assess(test)
    v = assess(regular)
    for i, key in enumerate(methods):
        yield dict(
            case=case,
            seed=seed,
            width=r,
            actions=K,
            method=key,
            **info,
            paired=t[i, 0],
            soft=t[i, 1],
            regret=t[i, 2],
            alignment=t[i, 3],
            native=v[i, 0],
            native_soft=v[i, 1],
        )


def run(j):
    mark(f"synth{j}")
    if j == 0:
        (T / "checks.json").write_text(json.dumps(check(), default=float))
    rows = []
    for case in cases[j::2]:
        for seed in range(20):
            for r in (3, 8):
                for K in (5, 11):
                    rows.extend(sim(case, seed, r, K))
        with open(T / f"synth{j}.csv", "w") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(case, len(rows), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
