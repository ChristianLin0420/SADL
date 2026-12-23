"""Independent paths, refit and frozen readouts, joint native success and feedback."""

from .correction import *
from experiments.cpa_decision import fit as f
from experiments.cpa_timing.score import fixed
from experiments.cpa_interaction import scenes
from experiments.cpa_decision import tasks
from types import SimpleNamespace

C = Path("runs/compatibility")
T = O.parent / "compatibility"
arms = "base weak fixed learn direct directlearn replay unproj random distill grid shuffle".split()


def small(m, x):
    x = x.reshape(-1, 224, 224, 3)
    with torch.no_grad():
        return np.concatenate(
            [probes.features(m, x[j : j + 96]) for j in range(0, len(x), 96)], 1
        )


def weights(s, m, frames, fit, val):
    f.T = 128
    z = small(m, frames)[0].reshape(-1, 4, 192).astype("f")
    _, score, loss, w = f.train_head(s, fit, val, z)
    return w, z, score[:, :, 0], loss


def ridge(x, y, t):
    u = x.mean(0)
    std = x.std(0).clip(0.00001)
    a = (x - u) / std
    w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * 10, a.T @ (y - y.mean(0)))
    return ((t - u) / std) @ w + y.mean(0)


def assess(m, xx, targets):
    out = {}
    for tag, x in xx.items():
        z = small(m, x).reshape(2, len(x), 2, 192)
        out[tag] = z[:, :, 1] - z[:, :, 0]
    rows = {}
    for j, name in enumerate(["Z", "H"]):
        a, b = out["fit"][j], out["dev"][j]
        F = np.random.default_rng(743).normal(size=(192, 384)) / np.sqrt(192)
        for kind, (u, v, Q) in targets.items():
            Y = u.mean(1)
            V = v.mean(1)
            for key, p in [
                ("ridge", ridge(a, Y, b)),
                (
                    "relu",
                    ridge(np.c_[a, (a @ F).clip(0)], Y, np.c_[b, (b @ F).clip(0)]),
                ),
                ("frozen", b @ Q.T),
            ]:
                if key == "frozen" and j == 1:
                    continue
                rows[name + "_" + kind + "_" + key] = float(
                    ((p - V) ** 2).mean() / V.var(0).mean()
                )
    return rows


def legacy_reset_diagnostic(m, w, d, z, truth, selected, n=128):
    # Retained only to quantify pre-reset discrepancies. Use feedback.py for decisions.
    # One feedback decision after 10 actions. Compare suffixes with 10 idle pads.
    X = []
    U = []
    env = tasks.env

    def start(i):
        env.reset(seed=901)
        env._set_state(truth["initial"][i].copy())

    for i, j in enumerate(selected[:n]):
        start(i)
        x = []
        a = d["actions"][i, j, :10]
        U.append(a)
        for t, u in enumerate(a):
            env.step(u.copy())
            if t in (4, 9):
                x.append(env.render().copy())
        X.append(x)
    mid = small(m, np.stack(X))[0].reshape(n, 2, 192)
    zz = np.concatenate([z[:n, 2:3], mid, z[:n, 3:]], 1).astype("f")
    actions = d["actions"][:n]
    bank = dict(
        context=np.stack(U),
        actions=np.pad(actions[:, :, 10:], ((0, 0), (0, 0), (0, 10), (0, 0))),
    )
    q = fixed(w, bank, zz).argmax(1)
    res = []
    for i, j in enumerate(q):

        def check(k):
            start(i)
            for u in np.concatenate([U[i], actions[i, k, 10:]]):
                obs = env.step(u.copy())[0]["state"]
            return int(env.eval_state(truth["goal"][i], obs)[0])

        res.append([j, check(j), check(selected[i])])
    return np.array(res)


def run(g):
    setup(f"scoring{g}")
    scenes.init()
    train, y, _ = inputs()
    alt = dict(np.load("runs/cross/new_sweeps.npz"))
    fit = dict(np.load(f.D / "fit.npz"))
    val = dict(np.load("runs/cross/val.npz"))
    frames = np.stack(
        [
            np.load(r / f"frame{i}.npy")
            for r, ids in [(f.R, range(768)), (Path("runs/cross"), range(40000, 40128))]
            for i in ids
        ]
    )
    natural = dict(np.load(C / "natural.npz"))
    truth = dict(np.load(T / "natural_truth.npz"))
    nat = np.stack([np.load(C / f"frame{i}.npy") for i in range(90000, 90512)])
    pairs = {}
    for name in ["paired", "conflict"]:
        a = np.load(C / f"{name}.npz")
        pairs[name] = (
            np.concatenate([a["x"], a["aim"][:, None]], 1),
            dict(
                actions=a["actions"].repeat(2, 0),
                context=np.zeros((len(a["x"]) * 2, 10, 2), "f"),
            ),
        )
    xx = {t: images(t) for t in ["fit", "dev"]}
    design = images("design")
    seq = [(s, k) for s in [7540 + g, 7542 + g] for k in ["A", "101", "100", "H"]]
    seq += [(7540, a + "_" + j) for j in ["on", "off"] for a in arms[g::2]]
    ref = {}
    while seq:
        for s, k in list(seq):
            dest = O / f"score_{s}_{k}.json"
            if dest.exists():
                seq.remove((s, k))
                continue
            if not (O / f"{s}_{k}.json").exists():
                continue
            now = time.time()
            if s not in ref:
                a = load(s, "A")
                v = small(a, design)[0].reshape(-1, 2, 192)
                targets = {}
                for kind in ("cue", "grid", "direct"):
                    B, Q, _ = transform(kind, design, v)
                    targets[kind] = (
                        *(raw(tag, kind, x) @ B for tag, x in xx.items()),
                        Q,
                    )
                w, _, _, _ = weights(s, a, frames, fit, val)
                _, coef = measure(SimpleNamespace(model=a), (train, y, alt))
                ref[s] = (w, coef, targets)
            prior, coef, targets = ref[s]
            assert (
                digest(checkpoint(s, k))
                == json.loads((O / f"{s}_{k}.json").read_text())["sha"]
            )
            m = load(s, k)
            paths, _ = measure(SimpleNamespace(model=m), (train, y, alt), True, coef)
            resp = assess(m, xx, targets)
            w, z, valscore, loss = weights(s, m, frames, fit, val)
            out = {"val": valscore, "val_A": fixed(prior, val, z[768:])}
            zn = small(m, nat)[0].reshape(-1, 4, 192).astype("f")
            out["natural"] = fixed(w, natural, zn)
            out["natural_A"] = fixed(prior, natural, zn)
            if k.endswith("_off") or k in ["A", "101", "100", "H"]:
                out["closed"] = legacy_reset_diagnostic(
                    m, w, natural, zn, truth, out["natural"].argmax(1)
                )
            for name, (x, bank) in pairs.items():
                zz = small(m, x)[0].reshape(len(x), 3, 192).astype("f")
                u = np.stack([zz[:, :2]] * 3 + [zz[:, 2:].repeat(2, 1)], 2).reshape(
                    -1, 4, 192
                )
                out[name] = fixed(w, bank, u).reshape(len(x), 2, 32)
                out[name + "_A"] = fixed(prior, bank, u).reshape(len(x), 2, 32)
            assert all(np.isfinite(a).all() for a in out.values())
            np.savez_compressed(dest.with_suffix(".npz"), **out)
            write(
                dest,
                dict(
                    paths=paths,
                    response=resp,
                    loss=loss,
                    seconds=time.time() - now,
                    peak=torch.cuda.max_memory_allocated(),
                ),
            )
            print(s, k, time.time() - now, np.mean(paths["Z"]["rotation"]), flush=True)
            seq.remove((s, k))
        if seq:
            time.sleep(2)


if __name__ == "__main__":
    run(int(sys.argv[1]))
