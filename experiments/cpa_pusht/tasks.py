"""Model-independent simulator rollouts. Physical labels are reserved for evaluation."""

from .data import *
import pandas as pd


def make():
    from stable_worldmodel.envs.pusht import PushT

    d = np.load(R / "data.npz")
    y = d["state"][1280:]
    ids = d["ids"][1280:]
    rng = np.random.default_rng(4387)
    bank = np.stack([rng.choice(512, 31, replace=False) for _ in y])
    u = np.concatenate(
        [np.zeros((len(y), 1, 5, 5, 2)), d["a"][bank, 2:7], d["a"][1280:, None, 2:7]], 1
    )
    assert u.shape == (256, 33, 5, 5, 2)
    env = PushT()
    env.render_action = False
    rows = []
    for i, (states, actions) in enumerate(zip(y, u)):
        src, goal = states[2], states[-1]
        for j, v in enumerate(actions):
            env.reset(seed=901)
            env._set_state(src.copy())
            initial = env._get_obs().copy()
            prev = initial.copy()
            travel = 0.0
            ever = False
            contact = False
            for a in v.reshape(25, 2):
                obs, _, _, _, _ = env.step(a.copy())
                cur = obs["state"].copy()
                travel += np.linalg.norm(cur[:2] - prev[:2])
                prev = cur
                ever = ever or bool(env.eval_state(goal, cur)[0])
                contact = contact or env.n_contact_points > 0
            norm = np.linalg.norm
            block = norm(cur[2:4] - goal[2:4])
            angle = abs(np.angle(np.exp(1j * (cur[4] - goal[4]))))
            rows.append(
                dict(
                    task=i,
                    episode=ids[i],
                    candidate=j,
                    success=int(env.eval_state(goal, cur)[0]),
                    ever=int(ever),
                    contact=int(contact),
                    agent=norm(cur[:2] - goal[:2]),
                    block=block,
                    angle=angle,
                    net=norm(cur[:2] - initial[:2]),
                    path=travel,
                    reset=norm(initial[:4] - src[:4]),
                    startblock=norm(src[2:4] - goal[2:4]),
                    block_hit=int(block < 20 and angle < np.pi / 9),
                )
            )
        if i % 32 == 0:
            print(i, flush=True)
    env.close()
    pd.DataFrame(rows).to_csv(D / "outcomes.csv.gz", index=False)
    np.savez_compressed(D / "bank.npz", commands=u, train_index=bank, episodes=ids)


if __name__ == "__main__":
    make()
