"""New cloned PushT pairs, independent of fitted policies and test labels."""

from .host import *
from experiments.cpa_feedback.common import scene, reset, env, play
from pathlib import Path

P = T / "panel"


def build(j, n):
    receive(f"panel{j}")
    P.mkdir(exist_ok=True)
    e = env()
    for i in range(126000 + j, 126128, n):
        rng = np.random.default_rng([i, 9590])
        x, goal, aim, v, normal, _ = scene(e, i)
        # Same policy-independent proposals and shared goal for both physical poses.
        # Unit direction and normal use only construction variables.
        along = rng.uniform(0.14, 0.58, (16, 1, 1))
        cross = rng.uniform(-0.22, 0.22, (16, 1, 1))
        commands = np.repeat(
            (along * v + cross * normal + rng.normal(0, 0.08, (16, 5, 2))).astype("f"),
            5,
            1,
        )
        init = []
        ends = []
        states = []
        hits = []
        for pose in x:
            reset(e, pose, goal)
            init.append(e.render().copy())
            for u in commands:
                reset(e, pose, goal)
                h, s = play(e, u)
                states.append(s)
                hits.append(h)
                ends.append(e.render().copy())
        np.savez_compressed(
            P / f"{i}.npz",
            x=x,
            goal=goal,
            init=init,
            aim=aim,
            commands=commands,
            states=np.asarray(states).reshape(2, 16, -1),
            hits=np.asarray(hits).reshape(2, 16),
            ends=np.asarray(ends).reshape(2, 16, 224, 224, 3),
        )
        if (i - j) % 16 == 0:
            print(i)


@torch.no_grad()
def evaluate(name):
    receive("panel_" + name)
    torch.cuda.set_per_process_memory_fraction(0.115)
    d = T / "models" / name
    m = model(9591).eval()
    m.load_state_dict(
        torch.load(d / "weights_epoch_1.pt", weights_only=True, map_location="cpu")
    )
    rows = []
    for i in range(126000, 126128, 4):
        items = [np.load(P / f"{k}.npz") for k in range(i, i + 4)]

        def stack(key):
            return np.stack([v[key] for v in items])

        def images(key):
            x = torch.tensor(stack(key).reshape(-1, 224, 224, 3), device="cuda")
            return pix(x)[:, None]

        x = images("init")
        g = images("aim")
        cmd = (
            torch.tensor((stack("commands") - mean) / std, device="cuda")
            .reshape(4, 16, 5, 10)
            .repeat_interleave(2, 0)
        )
        # Verify all five steps against native get_cost.
        info = dict(pixels=x[:, None], goal=g.repeat_interleave(2, 0)[:, None])
        cost = m.get_cost(info, cmd).reshape(4, 2, 16)
        z = m.rollout(info, cmd)["predicted_emb"][:, :, -1].reshape(4, 2, 16, -1)
        target = m.encode(dict(pixels=images("ends")))["emb"].reshape_as(z)
        goal = m._encode_goal(dict(goal=g.repeat_interleave(2, 0))).reshape(4, 2, 1, -1)
        torch.testing.assert_close(
            cost, (z - goal).square().sum(-1), atol=1e-4, rtol=1e-4
        )
        base = m.encode(dict(pixels=x))["emb"].reshape(4, 2, 1, -1)
        diff = lambda a: a - a.mean(2, keepdim=True)
        obj = lambda a: a[:, 1] - a[:, 0]
        stats = dict(
            pred=cost,
            realized=(target - goal).square().sum(-1),
            swap=(z - goal.roll(1, 0)).square().sum(-1),
            action=(cmd - cmd.mean(1, keepdim=True))
            .square()
            .sum((-1, -2))
            .reshape(4, 2, 16),
            hits=torch.tensor(stack("hits"), device="cuda"),
            effect=diff(target).square().mean((1, 2, 3)),
            mse=diff(z - target).square().mean((1, 2, 3)),
            interaction=obj(diff(target)).square().mean((1, 2)),
            residual=obj(diff(z - target)).square().mean((1, 2)),
            sensitivity=obj(base).square().mean((1, 2)),
        )
        rows.append({k: v.cpu().numpy() for k, v in stats.items()})
    out = {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
    print(
        "paired commands",
        out["hits"].shape,
        "effect R2",
        1 - out["mse"].sum() / out["effect"].sum(),
        "interaction R2",
        1 - out["residual"].sum() / out["interaction"].sum(),
    )
    np.savez(T / f"cross_{name}.npz", **out)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        build(*map(int, sys.argv[1:]))
    else:
        evaluate(sys.argv[1])
