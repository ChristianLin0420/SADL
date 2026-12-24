"""Goal-sensitive scores from nonprivileged features. No access to test labels."""

from .train import *


def features(q, u, z, g, idx):
    base = q[torch.arange(len(q)), idx]
    pred = q

    def length(x):
        return x.square().mean(-1).log1p()

    arm = u - u[torch.arange(len(u)), idx][:, None]
    # Scalar Gram statistics are invariant to an orthogonal latent change of basis.
    a = torch.stack(
        [
            length(pred - g[:, None, None]),
            length(pred - z[:, None, None]),
            length(pred - base[:, None]),
            length(pred),
            length(pred - pred.mean(1, keepdim=True)),
        ],
        -1,
    ).flatten(2)
    b = length(
        torch.diff(torch.cat([z[:, None, None].expand(-1, 16, 1, -1), pred], 2), dim=2)
    )
    c = torch.cat(
        [
            length(u),
            length(arm),
            length(u[:, :, 0].reshape(len(u), 16, 5, 2).mean(2))[:, :, None],
            length(u.mean(2))[:, :, None],
        ],
        -1,
    )
    return torch.cat([a, b, c], 2)


def scores(j, method):
    a = dataset(j, "n")
    p = a["p"][:, 0]
    ii = a["idx"].long()
    if method == "host":
        pred = p
    else:
        f = np.load(D / f"delta{j}{'D' if method=='E' else method}.npz")
        pred = p + gpu(f["nat"][:, 0]) * (float(f["alpha"]) if method == "E" else 1.0)
    obs = [a["u"][:, 0], a["z"][:, 0], a["g"], ii]
    x = torch.cat([features(q, *obs) for q in [p, pred]], -1)
    host = x[torch.arange(len(x)), ii]
    x = torch.cat([x, host[:, None].expand_as(x), x - host[:, None]], -1)
    cost = (pred[:, :, -1] - a["g"][:, None]).square().sum(-1)
    return x, cost, ii, a["ids"]


def run(method):
    receive(f"response_value{method}")
    X, d, idx, ids = [torch.cat(q) for q in zip(*[scores(j, method) for j in range(3)])]
    order = ids.argsort()
    X, d, idx = [v[order] for v in [X, d, idx]]
    assert torch.equal(ids[order], torch.arange(1024, device="cuda"))
    train = slice(544, None)
    mu = X[train].mean((0, 1))
    sd = X[train].std((0, 1)).clamp_min(1e-6)
    xx = ((X - mu) / sd).clamp(-6, 6)
    y = gpu(np.stack([read(f"f{i}.npz")["hit"] > 0 for i in range(544, 1024)]))
    estimates = []
    weights = []
    for s in range(3):
        torch.manual_seed(98762 + s)
        net = nn.Sequential(
            nn.Linear(xx.size(-1), 96),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        ).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.03)
        boot = torch.randint(len(y), (len(y),), device="cuda")
        for k in range(500):
            ids = boot[torch.randint(len(y), (48,), device="cuda")]
            logit = net(xx[train][ids]).squeeze(-1)
            hit = y[ids]
            advantage = hit - hit.gather(1, idx[train][ids, None])
            prob = logit.sigmoid()
            effect = prob - prob.gather(1, idx[train][ids, None])
            loss = (
                nn.functional.binary_cross_entropy_with_logits(logit, hit)
                + (effect - advantage).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            estimates.append(net.eval()(xx).squeeze(-1).sigmoid().cpu().numpy())
        weights.append(net.state_dict())
        print(method, s, float(loss))
    torch.save(dict(weights=weights, mu=mu, sd=sd), D / f"value{method}.pt")
    save(
        D / f"score{method}.npz",
        prob=estimates,
        cost=d.cpu().numpy(),
        idx=idx.cpu().numpy(),
    )


if __name__ == "__main__":
    run(sys.argv[1])
