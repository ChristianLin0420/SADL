"""Paired finite-action control with an imposed loss of the interaction channel."""

from .common import *
import csv


def ctr(x):
    return x - x.mean(-1, True)


def sq(x):
    return x.square().sum(-1)


def run(j, n):
    mark(f"synth{j}")
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.float64)
    records = []
    for seed in range(j, 20, n):
        torch.manual_seed(seed)
        for k in (2, 5, 11):
            roots = 384
            # Matched histories +/- x with identical arm cues and action sets.
            x = torch.tensor([1.0, -1.0]).repeat(roots)[:, None]
            arm = torch.randn(roots, 1).repeat_interleave(2, 0)
            a = torch.rand(roots, k) * 2 - 1
            a[:, 0] = -1
            a[:, 1] = 1
            if k >= 5:
                a[:, 2:4] = a[:, :2] * 0.95
            a = a.repeat_interleave(2, 0)
            cue = torch.where(torch.rand_like(x) < 0.85, x, -x)
            cue[512:] *= -1
            v = slice(512, None)
            for env in ["first_hit", "dense", "common"]:
                goal = torch.ones_like(x) if env == "common" else x
                t = arm + 0.8 * goal * a
                p = arm + 0.15 * a
                reward = (
                    ((t - arm) > 0.7).double()
                    if env == "first_hit"
                    else (t - arm + 0.8) / 1.6
                )
                top = reward.max(1).values
                win = reward >= top[:, None] - 0.06
                for anchor in (False, True):

                    def project(y):
                        if anchor:
                            return torch.cat([0 * y[:, :1], ctr(y[:, 1:])], 1)
                        return ctr(y)

                    d = project(t - p)
                    if k == 2 and anchor:
                        assert d.abs().max() == 0
                    teacher = p + d
                    m = teacher.masked_fill(~win, -torch.inf).amax(
                        1
                    ) - teacher.masked_fill(win, -torch.inf).amax(1)
                    for phase in [
                        "acquired",
                        "removed",
                        "hidden",
                        "distractor",
                        "history",
                    ]:
                        obs = {
                            "acquired": x,
                            "removed": 0 * x,
                            "hidden": 0 * x,
                            "distractor": cue,
                            "history": x,
                        }[phase]
                        X = torch.stack([project(a), project(a * obs)], 2)
                        fit = X[:512].reshape(-1, 2)
                        w = torch.linalg.solve(
                            fit.T @ fit + 1.0e-5 * torch.eye(2),
                            fit.T @ d[:512].flatten(),
                        )
                        u = X @ w if phase != "removed" else d * 0
                        s = p + u
                        resid = (sq(t - s) - sq(t - p) + sq(d) - sq(u - d)).abs()
                        cert = (m > 0) & ((teacher - s).abs().amax(1) < m / 2)
                        regret = top - reward.gather(1, s.argmax(1, True)).flatten()
                        bad = cert & (regret > 0.06000001)
                        assert (
                            not bad.any()
                            and resid.max() < 1e-10
                            and u.mean(1).abs().max() < 1e-10
                        )
                        if anchor:
                            assert u[:, 0].abs().max() == 0
                        # Predict interaction from the two extreme action scores.
                        recovered = (s[:, 1] - s[:, 0]) / 1.6
                        rows = lambda q: q[v].double().mean().item()
                        records.append(
                            dict(
                                seed=seed,
                                k=k,
                                env=env,
                                anchor=int(anchor),
                                phase=phase,
                                regret=rows(regret),
                                success=rows(regret <= 0.06),
                                feasible=rows(m > 0),
                                cert=rows(cert),
                                violations=int(bad.sum()),
                                identity=resid.max().item(),
                                fidelity=rows(sq(u - d) <= sq(d) + 1e-10),
                                interaction_mse=rows(
                                    (recovered - goal.flatten()).square()
                                ),
                                spread=rows(s.var(1)),
                                padding_shift=rows(
                                    (
                                        torch.cat(
                                            [
                                                u,
                                                u.gather(
                                                    1, torch.randint(k, (len(u), 2))
                                                ),
                                            ],
                                            1,
                                        ).mean(1)
                                        - u.mean(1)
                                    ).abs()
                                ),
                            )
                        )
    with (T / f"synthetic{j}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
