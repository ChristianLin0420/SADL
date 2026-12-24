"""Collect one CEM menu and measure 16 physical trajectories per natural start."""

from experiments.cpa_choice.branch import *
from pathlib import Path

D = Path(os.environ["RSP"])


def safe_menu(host, elite, rng):
    try:
        return make_menu(host, elite, rng)
    except AssertionError:
        # Native CEM can exceed the nominal action box. Keep its prefix exact.
        menu = np.clip(host[0] + rng.normal(0, 0.18, (16, 5, 2)), -1, 1).astype("f")
        idx = np.array([rng.integers(16)])
        menu[idx] = host
        assert len(np.unique(menu.reshape(16, 10), axis=0)) == 16
        print("fallback", np.abs(host).max())
        return menu, idx


def inventory(d):
    omit = set(natural(d)[0])
    for p in (T / "out").glob("*_seed*/evaluation.txt.json"):
        omit.update(json.loads(p.read_text())["eval_episodes"])
    rng = np.random.default_rng(101808)
    v = rng.permutation(np.setdiff1d(d.val, list(omit)))
    q = rng.permutation(np.setdiff1d(d.probe, list(omit)))
    print("available", len(v), len(q))
    assert len(v) >= 448
    ids = np.r_[v, q][:1024]
    assert len(np.unique(ids)) == 1024
    return ids, d.offset[ids] + rng.integers(d.l[ids] - 25)


def scaler(d):
    a = d.a[np.isin(d.ep, d.train)]
    return StandardScaler().fit(a[np.isfinite(a).all(1)])


def play25(w, act):
    state = []
    images = []
    hit = 0
    contact = []
    for k, u in enumerate(act):
        obs, _, done, _, _ = w.step(u.copy())
        if done and not hit:
            hit = k + 1
        contact.append(w.n_contact_points)
        if k in (4, 14, 24):
            images.append(w.render().copy())
            state.append(obs["state"].copy())
    return hit, state, images, contact


def save(path, **kw):
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


@torch.no_grad()
def run(j, n):
    receive(f"response_nat{j}")
    d = Data()
    ids, ix = inventory(d)
    sc = scaler(d)
    w = env()
    m = model(10699).eval()
    setup(m, 9501 + j % 3)
    solver = Solver(m, 1)
    start = time.time()
    for i in range(j, 1024, n):
        p = D / f"n{i}.npz"
        if p.exists():
            continue
        k = ix[i]
        x = d.x[k]
        g = d.x[k + 25]
        init, aim = d.read(np.array([k, k + 25]))
        z, goal = encode(m, np.stack([init, aim]))
        u, (pool, cost, elite, mu) = solver.solve(z, goal, noise(1012000 + i), True)
        plan = physical(u.cpu().numpy(), sc)
        selected = np.take_along_axis(pool, elite[..., None, None], 2)
        menu, idx = safe_menu(
            plan[:, :5],
            physical(selected, sc)[..., :5, :],
            np.random.default_rng(1013000 + i),
        )
        cmd = np.repeat(plan, 16, axis=0)
        cmd[:, :5] = menu
        assert np.array_equal(cmd[idx], plan)
        out = []
        for a in cmd:
            begin(w, x, g, False)
            out.append(play25(w, a))
        hit, state, images, contact = map(np.array, zip(*out))
        save(
            p,
            i=i,
            ep=ids[i],
            k=k,
            x=x,
            g=g,
            init=init,
            aim=aim,
            idx=idx[0],
            cmd=cmd,
            hit=hit,
            state=state,
            images=images,
            contact=contact,
            mean=sc.mean_,
            std=sc.scale_,
            cost=cost.min(-1),
            mu=mu,
        )
        if (i // n) % 5 == 0:
            print(i, time.time() - start)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
