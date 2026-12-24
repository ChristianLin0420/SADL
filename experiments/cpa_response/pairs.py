"""Paired scenes and identical commands. First eight commands are independent of the scene."""

from .data import D, save, env, scene, reset, play25, np, sys, time


def generate(w, i):
    rng = np.random.default_rng([1014000, i])
    for retry in range(80):
        key = 200000 + i + retry * 5000
        try:
            x, g, aim, v, n, _ = scene(w, key)
            if i >= 1024:
                x[1] = x[0].copy()
                if i < 1280:
                    a = rng.uniform(0, 2 * np.pi)
                    x[1, :2] += rng.uniform(16, 45) * np.array([np.cos(a), np.sin(a)])
                    assert (x[1, :2] > 20).all() and (x[1, :2] < 492).all()
                    reset(w, x[1])
                    assert not w.eval_state(g, x[1])[0]
            break
        except (AssertionError, RuntimeError):
            continue
    else:
        raise RuntimeError(i)
    rot = rng.uniform(-np.pi, np.pi, (16, 1, 1))
    rot[8:] = np.arctan2(v[1], v[0]) + rng.normal(0, 0.20, (8, 1, 1))
    moves = rng.uniform(0.17, 0.5, (16, 1, 1)) * np.concatenate(
        [np.cos(rot), np.sin(rot)], -1
    )
    cmd = (
        (moves + rng.normal(0, 0.09, (16, 5, 2)).repeat(5, axis=1))
        .clip(-1, 1)
        .astype("f")
    )
    out = []
    init = []
    for j, row in enumerate(x):
        for l, u in enumerate(cmd):
            reset(w, row, g)
            if i >= 1280 and j:
                w.variation_space["background"]["color"].value[:] = [213, 221, 235]
            else:
                w.variation_space["background"]["color"].value[:] = [248, 249, 245]
            if not l:
                init.append(w.render().copy())
            out.append(play25(w, u))
    hit, state, images, contact = map(np.array, zip(*out))
    if i >= 1280:
        assert np.array_equal(state[:16], state[16:]) and not np.array_equal(
            init[0], init[1]
        )
    return dict(
        i=i,
        key=key,
        retry=retry,
        x=x,
        g=g,
        aim=aim,
        init=init,
        cmd=cmd,
        hit=hit,
        state=state,
        images=images,
        contact=contact,
    )


def run(j, n):
    w = env()
    t = time.time()
    for b in range(j, 1536, n):
        i = (b % 6) * 256 + b // 6
        p = D / f"p{i}.npz"
        if not p.exists():
            save(p, **generate(w, i))
        if (b // n) % 10 == 0:
            print(i, b, time.time() - t)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
