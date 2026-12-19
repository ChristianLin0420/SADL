"""Diagnostic upper bound on achievable risk. Physical supervision only here."""

from .train import *
from experiments.budget.evaluate import natural
from experiments.use.replay import tasks


def fit(s, r, encoder):
    d = simulate(s, "scarce", r, 512, 256)
    x = d["observations"][:, :-5].reshape(-1, 32)
    u = np.concatenate([d["actions"][:, j : j + 124] for j in range(5)], -1).reshape(
        -1, 10
    )
    rng = np.random.default_rng(s + 500123)
    y = d["states"][:, 5:, 2:4].reshape(-1, 2)
    gs = d["states"][:, :-5].reshape(-1, 8).copy()
    angle = rng.uniform(-np.pi, np.pi, len(y))
    gs[:, 2:4] += 0.5 * np.c_[np.cos(angle), np.sin(angle)]
    goal = gs @ d["mixing"].T + 0.05 * rng.normal(size=x.shape)
    to = lambda v: torch.as_tensor(v, device="cuda", dtype=torch.float32)

    def features(x, g, a):
        return torch.cat(
            [
                to(x) @ encoder.mT,
                to(g) @ encoder.mT,
                to(a).expand(len(encoder), -1, -1),
            ],
            -1,
        )

    train = features(x, goal, u)
    mean = train.mean(1, keepdim=True)
    sd = train.std(1, keepdim=True).clamp_min(1e-5)
    train = (train - mean) / sd
    target = to(np.linalg.norm(y - gs[:, 2:4], axis=1))
    par = []
    for i, j in [(18, 64), (64, 64), (64, 1)]:
        par.extend(
            [
                torch.nn.Parameter(
                    to(
                        np.tile(
                            rng.normal(size=(i, j)) / np.sqrt(i), (len(encoder), 1, 1)
                        )
                    )
                ),
                torch.nn.Parameter(to(np.zeros((len(encoder), 1, j)))),
            ]
        )

    def pred(x):
        for i in (0, 2, 4):
            x = x @ par[i] + par[i + 1]
            if i < 4:
                x = torch.nn.functional.silu(x)
        return x.squeeze(-1)

    opt = torch.optim.Adam(par, lr=0.003)
    for _ in range(500):
        ix = torch.as_tensor(rng.integers(len(y), size=512), device="cuda")
        loss = (pred(train[:, ix]) - target[ix]).square().mean(1).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return (
        lambda x, g, u: pred(
            (features(x.repeat(32, 0), g.repeat(32, 0), u.reshape(-1, 10)) - mean) / sd
        )
        .reshape(len(encoder), 96, 32)
        .detach()
        .cpu()
        .numpy()
    )


if __name__ == "__main__":
    (E / "probe_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    old = pd.read_csv(E.parents[1] / "budget/evidence/new/choices.csv.gz")
    out = []
    for s, r in zip(SEEDS, radii):
        scorer = fit(
            s,
            r,
            torch.as_tensor(
                np.load(E / "weights" / f"4_{s}.npz")["encoder"], device="cuda"
            ),
        )
        for panel, o in [("balanced", 318), ("natural", 320)]:
            x, start, gs, goal, u, y, M, paths = (
                natural(s, r) if o == 320 else tasks(s, "scarce", r, o)
            )
            yy = paths(np.random.default_rng(s + o * 1000000 + 500000000), 128)
            phys = np.linalg.norm(
                yy[..., 2:4] - gs[0, None, :, None, 2:4], axis=-1
            ).mean(0)
            real = np.linalg.norm(y[..., 2:4] - gs[0, :, None, 2:4], axis=-1)
            a = old[(old.seed == s) & (old.panel == panel) & (old.model == "C10")]
            pair = np.stack(
                [
                    a[a.method == key].sort_values("task").action.to_numpy()
                    for key in ("whole", "paired")
                ],
                1,
            )
            ix = np.arange(96)
            for key, scores in zip(
                methods + ["simulation"], [*scorer(x, goal[0], u), phys]
            ):
                for bank, choices in [
                    ("pair", pair),
                    ("full", np.tile(np.arange(32), (96, 1))),
                ]:
                    c = choices[ix, np.take_along_axis(scores, choices, 1).argmin(-1)]
                    out.append(
                        dict(
                            seed=s,
                            panel=panel,
                            method=key,
                            bank=bank,
                            expected=(phys[ix, c] - phys.min(1)).mean(),
                            regret=(real[ix, c] - real.min(1)).mean(),
                            hit=(real[ix, c] <= 0.2).mean(),
                        )
                    )
        pd.DataFrame(out).to_csv(E / "probe.csv", index=False)
        print(s, flush=True)
