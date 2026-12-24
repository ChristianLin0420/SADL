"""Exploratory substitution and amplification audit, no refitting."""

from .evaluate import *
from .forecast import windows


@torch.no_grad()
def run():
    (E / "sensitivity_device.json").write_text(json.dumps(receipt(), indent=2) + "\n")
    rows = []
    for i, s in enumerate(SEEDS):
        gen, t, n, r = setup(i)
        net = Heads(s)
        par = {k: tt(v) for k, v in np.load(E / "heads" / f"{s}.npz").items()}
        net.load_state_dict({k: par.pop(k) for k in net.state_dict()})
        X, A, _, V, C = windows(gen(199, 128), t)

        def forecast(x, a):
            f = features(tt(x), tt(a), par)
            mu, _ = endpoints(net, f, tt(a), par)
            start = f[:, :, 0, :3] @ par["decoder"] + par["bias"]
            return torch.stack([mu, mu + par["phi"] ** 5 * (tt(x @ t.U) - start)])

        err = (forecast(X, A) - tt(V)).norm(dim=-1).cpu().numpy()
        eps = tt(np.random.default_rng(s + 92717).normal(size=(32, 2)))
        eps = torch.cat((eps, -eps))
        ix = np.arange(96)
        for panel in ("balanced", "natural"):
            x, start, gs, goal, u, y, M, paths = (
                natural(s, r) if panel == "natural" else tasks(s, "scarce", r, 191)
            )
            means = forecast(x.repeat(32, 0), u.reshape(-1, 5, 2)).view(2, 8, 96, 32, 2)
            samples = means[..., None, :] + par["sd"][:, None, None, None, None] * eps
            score = (
                (samples - tt(goal[0] @ t.U)[:, None, None, :])
                .norm(dim=-1)
                .mean(-1)
                .cpu()
                .numpy()
            )
            real = norm(y[..., 2:4] - gs[0, :, None, 2:4])
            for h, key in enumerate(["code", "observed"]):
                for j in [0, 2, 4, 6]:
                    act = score[h, j].argmin(-1)
                    dist = real[ix, act]
                    rows.append(
                        dict(
                            seed=s,
                            panel=panel,
                            model=models[j // 4],
                            method=names[j % 4],
                            start=key,
                            error=err[h, j].mean(),
                            contact=err[h, j, C[:, 0]].mean(),
                            regret=(dist - real.min(1)).mean(),
                            success=(dist <= 0.2).mean(),
                            movement=norm(y[ix, act, :2] - start[:, :2]).mean(),
                            command=norm(u[ix, act].sum(1)).mean(),
                            bank=norm(u.sum(2)).mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(E / "substitute.csv", index=False)


if __name__ == "__main__":
    run()
