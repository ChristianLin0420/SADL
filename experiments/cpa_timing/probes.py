"""Read-only measurements, with disjoint validation and controlled sweeps."""

from .core import *
from experiments.pusht.probe import features
from experiments.pusht_extension.stimuli import scenes, PushT
from experiments.cpa_pusht.train import history, projection, fit_switch
from scipy.stats import rankdata


def label(s):
    s = s.reshape(-1, 7)
    return np.c_[s[:, :4], np.sin(s[:, 4]), np.cos(s[:, 4])]


def rotation():
    env = PushT()
    paths = []
    images = []
    for i in range(24):
        path = np.zeros((41, 7))
        path[:, :4] = [62, 70, 195 + 24 * (i % 6), 198 + 30 * (i // 6)]
        path[:, 4] = np.arange(41) * 2 * np.pi / 41
        env.reset(seed=901)
        for state in path:
            env._set_state(state.copy())
            np.testing.assert_allclose(env._get_obs()[:5], state[:5], atol=1e-5)
            assert not any(env.space.shape_query(sh) for sh in env.agent.shapes)
            images.append(env.render().copy())
        paths.append(path)
    env.close()
    return np.stack(images), np.stack(paths)


def prepare(b):
    cache = R / "sweeps.npz"
    if not cache.exists():
        bank = scenes()
        bank["rotation"] = rotation()
        np.savez_compressed(
            cache,
            **{k: v for k, (v, p) in bank.items()},
            **{k + "y": label(p) for k, (v, p) in bank.items()}
        )
    with np.load(cache) as f:
        sweeps = dict(f)
    ids = [
        e
        for e in np.random.default_rng(901).permutation(b.ids["val"])
        if b.lengths[e] >= 40
    ][:128]
    offsets = b.offset[ids] + (b.lengths[ids] - 40) // 2
    val = np.concatenate([b.file["pixels"][i : i + 40 : 5] for i in offsets])
    vy = label(b.file["state"][:][offsets[:, None] + np.arange(0, 40, 5)])
    train = np.load(OLD / "frames.npy", mmap_mode="r")[512:768].reshape(-1, 224, 224, 3)
    ty = label(np.load(OLD / "data.npz")["state"][512:768])
    atomic_json(D / "probes.json", dict(val=list(map(int, ids)), sweeps=sha(cache)))
    return train, ty, val, vy, sweeps


def drift(r):
    if r.k not in "CSX":
        return {}
    obs = extract(r.model, np.load(OLD / "frames.npy", mmap_mode="r")[:512])
    u = np.load(OLD / "data.npz")["cmd"][:512].mean(2)
    mu, q = projection(obs)
    h = history(u)
    if r.k == "X":
        h = np.roll(h, 1, 0)
    h = h.reshape(-1, 4)
    h = np.linalg.solve(np.linalg.cholesky(h.T @ h / len(h)), h.T).T
    z = obs - mu
    j, l = [s.reshape(-1, 192).T @ h / len(h) for s in [z[:, 2:-1], z[:, 3:]]]
    par = fit_switch(z, u, q.T)
    v = q @ par["q"].T
    fixed = q @ par["reg"][-4:-2].T
    f = np.linalg.svd(fixed - v @ (v.T @ fixed), full_matrices=False)[0]
    M = r.weights[r.k]
    leak = max(
        np.linalg.norm(v.T @ x @ M) / max(np.linalg.norm(v.T @ x), 1e-12)
        for x in (j, l)
    )
    contrast = [a @ j @ M @ l.T @ a - b @ j @ M @ l.T @ b for a, b in zip(f.T, v.T)]
    return dict(leak=float(leak), contrast=list(map(float, contrast)))


def measure(r, bank, pulse=False):
    state = rng_state()
    train, ty, val, vy, sweeps = bank
    trainz = features(r.model, train)
    valz = features(r.model, val)
    sweeps_z = (
        {}
        if pulse
        else {k: features(r.model, sweeps[k]) for k in ["agent", "block", "rotation"]}
    )
    row = dict(step=r.i, branch=r.k, drift={} if pulse else drift(r))
    for n, key in enumerate(["Z", "H"]):
        z = trainz[n]
        scale = np.maximum(z.std(0), 1e-8)
        x = (z - z.mean(0)) / scale
        w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (ty - ty.mean(0)))

        def pred(u):
            return (u - z.mean(0)) / scale @ w + ty.mean(0)

        v = valz[n]
        p = pred(v)
        train_spread = float(np.linalg.norm(z.std(0)))
        val_spread = float(np.linalg.norm(v.std(0)))
        a = np.linalg.eigvalsh(np.cov(v.T)).clip(1e-15)
        a /= a.sum()
        d = dict(
            rank=float(np.exp(-(a * np.log(a)).sum())) if val_spread > 0 else 0.0,
            train_spread=train_spread,
            val_spread=val_spread,
            r2=(1 - ((p - vy) ** 2).sum(0) / ((vy - vy.mean(0)) ** 2).sum(0)).tolist(),
        )
        jump = lambda y: np.linalg.norm(
            np.diff(y.reshape(-1, 8, y.shape[-1]), axis=1), axis=-1
        ).flatten()
        move = jump(vy[:, 2:4]) > 5
        ranks = rankdata(jump(v))
        t = int(move.sum())
        d["motion_auc"] = float(
            (ranks[move].sum() - t * (t + 1) / 2) / t / (len(move) - t)
        )
        for i, (k, sz) in enumerate(sweeps_z.items()):

            def diff(u):
                p = u.reshape(24, 41, -1)
                return p - p[:, :1]

            select = slice(2 * i, 2 * i + 2)
            true = diff(sweeps[k + "y"][:, select])
            err = diff(pred(sz[n])[:, select]) - true
            disp = np.linalg.norm(diff(sz[n]), axis=2)
            raw = np.sqrt((disp**2).mean())
            d[k] = dict(
                error=(
                    np.linalg.norm(err, axis=(1, 2)) / np.linalg.norm(true, axis=(1, 2))
                ).tolist(),
                raw=float(raw),
                normalized=float(raw / train_spread) if train_spread > 0 else None,
                profile=disp.mean(0).tolist(),
            )
        row[key] = d
    json.dumps(row, allow_nan=False)
    restore_rng(state)
    return row
