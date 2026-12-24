"""Illustrative frozen A trajectories at the gain and harm extremes, without fitting."""

from .data import *
from .analysis import load, choose
from stable_worldmodel.envs.pusht import PushT


def main():
    outcomes = load()
    demo = np.load(D / "bank.npz")["commands"]
    state = np.load(R / "data.npz")["state"][1280:]
    ix = np.arange(len(state))
    ref = np.load(D / "ref_4200.npz")
    seed = np.load(D / "scores_4200_A.npz")
    c = ref["native"][:, :32].argmin(1)
    k, ok = choose(seed["switch"][:, :32], ref["move"][:, :32], c, True)
    gaps = outcomes["block"][ix, k] - outcomes["block"][ix, c]
    env = PushT()
    env.render_action = False
    examples = []
    for i in (gaps.argmin(), gaps.argmax()):
        states = []
        for j in (c[i], k[i], 32):
            env.reset(seed=901)
            env._set_state(state[i, 2].copy())
            path = [env._get_obs().copy()]
            for a in demo[i, j].reshape(-1, 2):
                path.append(env.step(a.copy())[0]["state"].copy())
            assert (
                abs(
                    np.linalg.norm(path[-1][2:4] - state[i, -1, 2:4])
                    - outcomes["block"][i, j]
                )
                < 0.001
            )
            states.append(np.array(path).tolist())
        examples.append(
            dict(
                task=int(i),
                native=int(c[i]),
                capped=int(k[i]),
                states=states,
                goal=state[i, -1].tolist(),
                diff=float(gaps[i]),
            )
        )
    env.close()
    dump(D / "examples.json", examples)
    np.savez_compressed(D / "test_states.npz", states=state)


if __name__ == "__main__":
    main()
