"""First discordances in fixed order. Exact physics replay from original starts."""

from .prepare import T, R, ref, init, h5py, json, np
from .analysis import aliases, read, SEEDS


def main():
    tr = np.load(T / "val_truth.npz")
    val = np.load(R / "val.npz")
    truth = tr["outcomes"]
    episodes = read("validation")
    init()
    env = ref.env
    out = {}
    with h5py.File("/root/shared_wm_data/hf/datasets/pusht_expert_train.h5", "r") as f:
        for s in SEEDS:
            q = np.load(T / f"{s}_scores.npz")
            arms = aliases(read(f"{s}_pilot")["blocks"][-1])
            match = read(f"{s}_matched")["reuse"]
            other = q[match + "_sw"] if match else np.load(T / f"{s}_matched.npz")["sw"]
            a, b = q[arms["C"] + "_sw"][:, :32].argmax(1), other[:, :32].argmax(1)
            ix = np.arange(len(a))
            delta = truth[ix, a, 9] - truth[ix, b, 9]
            for sign, label in [(1, "win"), (-1, "loss")]:
                rows = ix[delta == sign]
                if not len(rows) or label in out:
                    continue
                i = int(rows[0])
                pos = episodes["offset"][i]
                x = f["state"][pos].astype(float)
                x[:2] += np.random.default_rng(73670 + 30000 + i).uniform(-4, 4, 2)

                def reset(z):
                    env.reset(seed=901)
                    env._set_state(z.copy())
                    return env._get_obs()

                reset(x)
                for u in val["context"][i]:
                    env.step(u.copy())
                src = env._get_obs()
                paths = []
                for k in [a[i], b[i]]:
                    seq = [reset(src)]
                    np.testing.assert_allclose(seq[0], tr["initial"][i], atol=1e-7)
                    for u in val["actions"][i, k]:
                        seq.append(env.step(u.copy())[0]["state"])
                    np.testing.assert_allclose(
                        seq[-1], truth[i, k, :7], rtol=0, atol=1e-7
                    )
                    paths.append(np.array(seq).tolist())
                out[label] = dict(
                    seed=s,
                    episode=episodes["episodes"][i],
                    index=i,
                    commands=[int(a[i]), int(b[i])],
                    goal=tr["goal"][i].tolist(),
                    paths=paths,
                )
    (T / "cases.json").write_text(json.dumps(out, indent=2))
    print("replayed", list(out))


if __name__ == "__main__":
    main()
