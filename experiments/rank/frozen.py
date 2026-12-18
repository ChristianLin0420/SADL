"""Readout alone on the unchanged development C10/H10 weights."""

import numpy as np, torch
from experiments.response.run import Model, arrays, receipt, write_json
from experiments.use.env import sample
from .screen import OLD, E
from mh_peira_svreg.action_cost import initialize, offsets, cost_loss


def run():
    assert __import__("json").loads((E / "screen.json").read_text())["passed"]
    dev = receipt()
    seeds = list(range(11000, 11016))
    f = dict(np.load(OLD / "scarce_11000.npz"))
    ds = [
        {
            name: sample(s, "scarce", r, o, n)
            for name, o, n in [("train", 0, 32), ("more", 83, 320), ("delta", 99, 64)]
        }
        for s, r in zip(seeds, f["radius"])
    ]
    x, a = [
        torch.cat([arrays(ds, k, v) for k in ["train", "more"]], 1)
        for v in ["observations", "actions"]
    ]
    base = arrays(ds, "delta", "observations")[:, :, 0]
    pool = base[:, :32] - base[:, 32:]
    n = len(ds)
    for kind in ["C10", "H10"]:
        state = dict(np.load(OLD / "models" / "scarce_11000_grid" / (kind + ".npz")))
        for shape in [True, False]:
            m = Model(ds, seeds, 3, "biased").cuda()
            m.interaction()
            m.load_state_dict(
                {k: torch.as_tensor(v, device="cuda") for k, v in state.items()}
            )
            m.requires_grad_(False)
            m.cost = torch.nn.Parameter(initialize(n, 3, 810000 + seeds[0], "cuda"))
            opt = torch.optim.Adam([m.cost], lr=0.003)
            gen = torch.Generator(device="cuda").manual_seed(741000 + seeds[0])
            rows = torch.randint(
                x.size(1), (450, n, 24, 1), device="cuda", generator=gen
            )
            start = torch.randint(103, rows.shape, device="cuda", generator=gen)
            ix = torch.arange(n, device="cuda")[:, None, None]
            st = torch.full((n, 1, 1), shape, device="cuda")
            for i in range(450):
                j = start[i] + torch.arange(17, device="cuda") + 10
                obs = x[ix, rows[i], j]
                act = a[ix, rows[i], j[..., :-1]]
                U = torch.as_tensor(
                    f["full" + str(i % 2)], device="cuda", dtype=x.dtype
                )
                d = draw(pool, U, gen)
                loss = cost_loss(m, m.encode(obs), obs, act, U, d, st, ~st)
                opt.zero_grad()
                loss.sum().backward()
                opt.step()
            assert torch.isfinite(m.cost).all()
            for k, v in state.items():
                np.testing.assert_array_equal(m.state_dict()[k].cpu().numpy(), v)
            tag = kind + ("S" if shape else "D")
            np.savez_compressed(E / (tag + ".npz"), cost=m.cost.detach().cpu().numpy())
            print(tag, loss.mean().item(), flush=True)
    write_json(E / "frozen.json", dict(device=dev, seeds=seeds, steps=450))


def draw(pool, U, g):
    n = len(pool)
    idx = torch.randint(pool.size(1), (n, 288), generator=g, device=pool.device)
    raw = pool[torch.arange(n, device=pool.device)[:, None], idx]
    return offsets(
        raw, U, 0.25 + 0.5 * torch.rand(n, 288, 1, generator=g, device=pool.device)
    )


if __name__ == "__main__":
    run()
