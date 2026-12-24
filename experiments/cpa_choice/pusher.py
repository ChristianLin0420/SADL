"""Negative control for factor specificity. Swap only the pusher at reset."""

from .replay import *


@torch.no_grad()
def run(j):
    receive(f"choice_pusher{j}")
    m = model(99).eval()
    setup(m, j + 9501)
    solver = Solver(m, 4)
    e = env()
    for i in range(256, 320):
        if i % 3 != j:
            continue
        a = load(i)
        b = (i // 2) % 2
        original = a["x"][b]
        g = a["g"]
        rng = np.random.default_rng([99120, i])
        for attempt in range(100):
            x = original.copy()
            v = rng.uniform(0, np.pi * 2)
            x[:2] += np.array([np.cos(v), np.sin(v)]) * rng.uniform(18, 46)
            try:
                assert (x[:2] >= 20).all() and (x[:2] <= 492).all()
                reset(e, x, g)
                assert not e.eval_state(g, x)[0]
            except AssertionError:
                continue
            break
        else:
            raise RuntimeError(i)
        img = e.render().copy()
        images = []
        worlds = []
        h = []
        for act in a["commands"][b]:
            w = env()
            reset(w, x, g)
            h.append(execute(w, act)[0])
            images.append(w.render().copy())
            worlds.append(w)
        z = encode(m, np.stack(images))
        draw = noise(982000 + i)
        goal = torch.tensor(a["goal"], device="cuda")
        q = torch.cat([solver.solve(sub, goal, draw)[0] for sub in z.split(4)])
        sc = StandardScaler()
        sc.mean_ = a["mean"]
        sc.scale_ = a["std"]
        repl = physical(q.cpu().numpy(), sc)
        for k, w in enumerate(worlds):
            h2 = execute(w, repl[k])[0]
            w.close()
            h[k] = h[k] or (25 + h2 if h2 else 0)
        cmd = torch.tensor(scale(a["commands"][b : b + 1], sc), device="cuda")
        cost = (
            (rollout(m, encode(m, img[None]), cmd)[:, :, -1] - goal[:, None])
            .square()
            .sum(-1)
        )
        np.savez(
            B / f"push{i}.npz",
            x=x,
            b=b,
            hits=h,
            repl=repl,
            cost=cost.cpu().numpy(),
            attempt=attempt,
        )
        print(i)


if __name__ == "__main__":
    run(int(sys.argv[1]))
