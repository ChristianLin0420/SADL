"""Remote integrity checks, training exposure and reproducible physical examples."""

from .analysis import D, read, SEEDS, ARMS, distances, export
from pathlib import Path
import gzip, json, hashlib
import numpy as np
import pandas as pd

R = Path("runs/timing")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    pairs = {
        "A": "BB",
        "HC": "HH",
        "HE": "HB",
        "HL": "BH",
        "CE": "CH",
        "CL": "HC",
        "SE": "SH",
        "SL": "HS",
        "CS": "XH",
    }
    assert not set(read("bank.json")["episodes"]) & set(
        json.loads((D.parent / "decision/evidence/tasks.json").read_text())["episodes"]
    )
    paths = []
    audit = []

    def verify(path, expected):
        assert sha(path) == expected, path
        paths.append(path)

    for path, key in read("bank.json")["files"].items():
        verify(Path(path), key)
    verify(R / "paired.npz", read("paired.json")["sha"])
    verify(R / "sweeps.npz", read("probes.json")["sweeps"])
    table = np.load(D / "choices.npz")
    choices = dict(zip(map(tuple, table["columns"]), table["choices"]))
    for si, s in enumerate(SEEDS):
        prefix = {}
        for arm in ARMS + ["actions", "rgb"]:
            tag = f"{s}_{arm}"
            head = read(tag + "_head.json")
            verify(R / (tag + "_head.pt"), head["weights"])
            scores = R / (tag + "_head.npz")
            verify(scores, head["scores"])
            values = np.load(scores)
            q = values["score"][:, :32]
            assert len(head["loss"]) == 16 and np.isfinite(q).all()
            np.testing.assert_allclose(
                q[:, :, 0],
                (1 - q[:, :, 12]) * q[:, :, 6] + q[:, :, 12] * q[:, :, 9],
                atol=3e-7,
            )
            choice = q[:, :, 0].argmax(1)
            assert np.array_equal(choice, choices[arm, "switch"][si])
            if arm not in ARMS:
                continue
            ref = values["native"][:, :32].argmin(1)
            fallback = np.where(
                q[:, :, 0].max(1) - q[np.arange(768), ref, 0] > head["threshold"],
                choice,
                ref,
            )
            np.testing.assert_array_equal(fallback, choices[arm, "protected"][si])
            info = read(tag + ".json")
            verify(R / (tag + ".pt"), info["weights"])
            path = R / (tag + ".json.gz")
            verify(path, info["logs"])
            logs = json.load(gzip.open(path, "rt"))
            assert len(logs) == 5017 and all(
                r["step"] == i + 1 and np.isfinite(list(r.values())).all()
                for i, r in enumerate(logs)
            )
            for key, n in [("warm", 256), (pairs[arm][0], 2304)]:
                h = hashlib.sha256(
                    json.dumps(logs[:n], sort_keys=True).encode()
                ).hexdigest()
                assert prefix.setdefault(key, h) == h
            assert all("aux" not in r for r in logs[4352:])
            row = dict(
                seed=s,
                training_gpu=int(s >= 7406),
                arm=arm,
                peak_gib=info["peak"] / 2**30,
                final_train_loss=logs[-1]["loss"],
            )
            for j, k in enumerate(pairs[arm]):
                part = logs[256 + j * 2048 : 2304 + j * 2048]
                assert sum("clip_delta" in r for r in part) == 2048 * (k in "CSX")
                assert sum("aux" in r for r in part) == 2048 * (k != "B")
                row[f"clip_total{j+1}"] = sum(r.get("clip_delta", 0.0) for r in part)
                row[f"clip_rate{j+1}"] = np.mean([r["norm"] > 1 for r in part])
                row[f"max_cond{j+1}"] = max(r.get("condition", 0.0) for r in part)
            audit.append(row)
    export("audit", audit)
    paths += sorted(R.glob("frame*.npy")) + [R / "test.npz", R / "test_truth.npz"]
    paths += sorted(Path("experiments/cpa_timing").glob("*.py"))
    paths += sorted(D.glob("*.json")) + sorted(D.glob("*.npz"))
    (D / "remote.sha256").write_text(
        "".join(f"{sha(p)}  {p}\n" for p in sorted(set(paths)))
    )
    print(
        "Verified matched logs, endpoint hashes, head hashes, switched scores and protected choices",
        len(audit),
        flush=True,
    )


def cases():
    from stable_worldmodel.envs.pusht import PushT

    from experiments.pusht.data import DATA, h5py

    env = PushT()
    b = np.load(D / "endpoints.npz")
    truth = b["outcomes"]
    t = np.load(D / "choices.npz")
    u = dict(zip(map(tuple, t["columns"]), t["choices"]))
    commands = np.load(R / "test.npz")["actions"]
    idx = np.arange(512)
    large = distances(b["initial"], b["goal"])[:512, 3] >= 20
    ce, cl = [u[a, "switch"][:, :512] for a in ["CE", "CL"]]
    delta = truth[idx, ce, 9] - truth[idx, cl, 9]
    rows = []
    frames = []
    trajectories = []
    for sign in [1, -1]:
        eligible = np.argwhere((delta == sign) & large[None])
        if not len(eligible):
            eligible = np.argwhere(delta == sign)
        if not len(eligible):
            continue
        s, i = eligible[0]
        env.reset(seed=901)
        # The recorded initial is the observation AFTER _set_state's physics step.
        # Reconstruct the input to that reset using the exact context commands.
        with h5py.File(DATA, "r") as dataset:
            start = dataset["state"][read("bank.json")["offsets"][i]].astype(float)
        start[:2] += np.random.default_rng(73670 + 20000 + i).uniform(-4, 4, 2)
        env._set_state(start.copy())
        for command in np.load(R / "test.npz")["context"][i]:
            env.step(command.copy())
        src = env._get_obs().copy()
        goal = np.load(R / f"frame{20000+i}.npy")[-1]
        for arm, j in [("CE", ce[s, i]), ("CL", cl[s, i])]:
            env.reset(seed=901)
            env._set_state(src.copy())
            np.testing.assert_allclose(env._get_obs(), b["initial"][i], atol=1e-7)
            imgs = [env.render().copy()]
            traj = [env._get_obs().copy()]
            for n, cmd in enumerate(commands[i, j]):
                x = env.step(cmd.copy())[0]["state"]
                traj.append(x.copy())
                if n in [7, 15, 24]:
                    imgs.append(env.render().copy())
            np.testing.assert_allclose(x, truth[i, j, :7], atol=1e-5)
            frames.append(imgs + [goal])
            trajectories.append(traj)
            rows.append(
                dict(
                    seed=int(s + 7400),
                    task=int(i),
                    episode=int(t["episode"][i]),
                    arm=arm,
                    choice=int(j),
                    success=int(truth[i, j, 9]),
                    large=bool(large[i]),
                )
            )
    env.close()
    np.savez_compressed(D / "cases.npz", images=frames, paths=trajectories)
    (D / "cases.json").write_text(json.dumps(rows, indent=2))
    print("Replayed", len(rows), "candidate trajectories")


if __name__ == "__main__":
    cases()
    main()
