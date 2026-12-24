"""Reset from pre-step source, require exact replay, evaluate both fixed and refreshed commands."""

from .score import *
from experiments.cpa_dynamic.prepare import h5py


def sources(n, truth, d):
    env = tasks.env
    src = []
    with h5py.File("/root/shared_wm_data/hf/datasets/pusht_expert_train.h5", "r") as h:
        for i, row in enumerate(truth["offset"][:n]):
            x = h["state"][row].astype(float)
            x[:2] += np.random.default_rng(73670 + 90000 + i).uniform(-4, 4, 2)
            env.reset(seed=901)
            env._set_state(x)
            for u in d["context"][i]:
                env.step(u.copy())
            src.append(env._get_obs())
            env.reset(seed=901)
            env._set_state(src[-1].copy())
            np.testing.assert_allclose(
                env._get_obs(), truth["initial"][i], atol=1.0e-7, rtol=0
            )
    return src


def evaluate(m, w, d, nat, truth, sel, src):
    env = tasks.env
    n = len(sel)

    def reset(i):
        env.reset(seed=901)
        env._set_state(src[i].copy())

    bank = []
    U = []
    X = []
    actions = d["actions"][:n]
    for i, j in enumerate(sel):
        reset(i)
        a = actions[i, j, :10]
        U.append(a)
        row = [nat[i, 2]]
        for t, u in enumerate(a):
            env.step(u.copy())
            if t in [4, 9]:
                row.append(env.render().copy())
        row.append(nat[i, 3])
        X.append(row)
        bank.append(
            tasks.proposals(
                visible(row[2]),
                visible(row[3]),
                tasks.donors,
                np.random.default_rng(70000 + i),
            )
        )
    z = small(m, np.stack(X))[0].reshape(n, 4, 192).astype("f")
    pad = np.pad(actions[:, :, 10:], ((0, 0), (0, 0), (0, 10), (0, 0)))
    out = {"sel": sel}

    def sim(i, a):
        reset(i)
        for u in np.concatenate([U[i], a]):
            obs = env.step(u.copy())[0]["state"]
        return np.r_[obs, env.eval_state(truth["goal"][i], obs)[0]]

    replay = np.array([sim(i, actions[i, j, 10:]) for i, j in enumerate(sel)])
    y = truth["y"][np.arange(n), sel]
    np.testing.assert_allclose(replay[:, :7], y[:, :7], atol=1.0e-6, rtol=0)
    np.testing.assert_array_equal(replay[:, -1], y[:, -1])
    out.update(replay=replay[:, -1], maxdiff=abs(replay[:, :7] - y[:, :7]).max())
    for k, b in [("suffix", pad), ("renew", np.stack(bank))]:
        score = fixed(w, dict(actions=b, context=np.stack(U)), z)
        q = score.argmax(1)
        out[k + "_selected"] = q
        out[k] = np.array(
            [
                sim(i, b[i, j, :15] if k == "suffix" else b[i, j])[-1]
                for i, j in enumerate(q)
            ]
        )
    return out


def main(g):
    setup(f"feedback{g}")
    tasks.init()
    n = 128
    fit = dict(np.load(f.D / "fit.npz"))
    val = dict(np.load("runs/cross/val.npz"))
    frames = np.stack(
        [
            np.load(r / f"frame{i}.npy")
            for r, ids in [(f.R, range(768)), (Path("runs/cross"), range(40000, 40128))]
            for i in ids
        ]
    )
    d = dict(np.load(C / "natural.npz"))
    truth = dict(np.load(T / "natural_truth.npz"))
    src = sources(n, truth, d)
    nat = np.stack([np.load(C / f"frame{i}.npy") for i in range(90000, 90512)])
    s = 7540
    todo = ["A", "101", "100", "H"][g::2] + [a + "_off" for a in arms[g::2]]
    while todo:
        for k in list(todo):
            p = O / f"score_{s}_{k}.npz"
            dest = O / f"feedback_{s}_{k}.npz"
            if dest.exists():
                todo.remove(k)
                continue
            if not p.with_suffix(".json").exists():
                continue
            m = load(s, k)
            w, *_ = weights(s, m, frames, fit, val)
            scores = np.load(p)["natural"][:n]
            z = small(m, nat)[0].reshape(-1, 4, 192).astype("f")
            q = fixed(w, d, z)[:n]
            np.testing.assert_allclose(q, scores, atol=2.0e-6, rtol=0)
            np.testing.assert_array_equal(q.argmax(1), scores.argmax(1))
            out = evaluate(m, w, d, nat, truth, scores.argmax(1), src)
            np.savez_compressed(dest, **out)
            print(
                k,
                out["maxdiff"],
                out["replay"].sum(),
                out["suffix"].sum(),
                out["renew"].sum(),
                flush=True,
            )
            todo.remove(k)
        if todo:
            time.sleep(2)


if __name__ == "__main__":
    main(int(sys.argv[1]))
