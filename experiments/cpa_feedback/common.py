import os, sys, time, json, hashlib
from pathlib import Path
import numpy as np
import torch
from hydra.utils import instantiate
import stable_pretraining as spt
from stable_worldmodel.envs.pusht import PushT
from experiments.pusht.data import pixels

R = Path("/dev/shm/agent2_fb14")
C = R / "hf/checkpoints"
A = C / "intact/single_task/seed3072/pusht"
D = R / "evidence"
D.mkdir(exist_ok=True)
stats = json.loads((A / "action_stats.json").read_text())
mean = np.array(stats["mean"], dtype="f")
std = np.array(stats["std"], dtype="f")


def load(s=3072):
    d = C / f"intact/single_task/seed{s}/pusht"
    model = instantiate(json.loads((d / "config.json").read_text()))
    model.load_state_dict(
        torch.load(d / "weights_epoch_1.pt", map_location="cpu", weights_only=True),
        strict=True,
    )
    return model.cuda().eval()


def receipt(name):
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    import subprocess

    g = int(os.environ["CUDA_VISIBLE_DEVICES"])
    uid = subprocess.check_output(
        ["nvidia-smi", "-i", str(g), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    dev = str(torch.cuda.get_device_properties(0).uuid)
    assert dev.lower().replace("gpu-", "") == uid.lower().replace("gpu-", ""), (
        uid,
        dev,
    )
    (D / (name + ".json")).write_text(
        json.dumps(dict(gpu=g, uuid=uid, pid=os.getpid(), torch=str(torch.__version__)))
    )


def code(model, x):
    return model.encode(dict(pixels=pixels(x)[:, None]))["emb"][:, 0]


def command(model, z, g, prev):
    u = model.action_encoder(prev.reshape(-1, 1, 10))[:, 0]
    return model.intent_actor.action_mean(z, g - z, u)


def raw(model, z, g, prev):
    h = torch.tensor((prev - mean) / std, device="cuda")
    return command(model, z, g, h).reshape(-1, 5, 2).cpu().numpy() * std + mean


def env():
    e = PushT()
    e.render_action = False
    e.variation_space["background"]["color"].value[:] = [248, 249, 245]
    return e


def reset(e, x, goal=None):
    e.reset(seed=901)
    e.block.velocity = (0.0, 0.0)
    e.block.angular_velocity = 0.0
    e._set_state(x.copy())
    np.testing.assert_allclose(e._get_obs(), x, atol=1e-6, rtol=0)
    assert not any(e.space.shape_query(sh) for sh in e.agent.shapes)
    if goal is not None:
        e._set_goal_state(goal.copy())


def play(e, a):
    hit = 0
    for k, u in enumerate(a):
        obs, _, done, _, _ = e.step(u.copy())
        if done and hit == 0:
            hit = k + 1
    return hit, obs["state"].copy()


def scene(e, i):
    rng = np.random.default_rng([940011, i])
    for _ in range(64):
        angle = rng.uniform(0, 2 * np.pi)
        v = np.array([np.cos(angle), np.sin(angle)])
        n = np.array([-v[1], v[0]])
        center = rng.uniform(220, 292, 2)
        p = center - v * rng.uniform(95, 171) + n * rng.uniform(-15, 15)
        theta = rng.uniform(0, 2 * np.pi)
        rot = rng.uniform(0.17, 0.48)
        off = rng.uniform(9, 23)
        x = np.array(
            [
                np.r_[
                    p,
                    center + (j * n * off if i % 2 else 0.0),
                    (theta + (0 if i % 2 else j * rot)) % (2 * np.pi),
                    0.0,
                    0.0,
                ]
                for j in (-1, 1)
            ]
        )
        try:
            for a in x:
                reset(e, a)
        except AssertionError:
            continue
        break
    else:
        raise RuntimeError(i)
    gen = np.random.default_rng([940012, i])
    j = gen.integers(2)
    m = center + gen.uniform(-32, 32) * n
    t = center + gen.uniform(18, 65) * v + gen.uniform(-32, 32) * n
    k = gen.integers(10, 18)
    goal_cmd = np.repeat(
        np.stack([(m - p) / (41 * k), (t - m) / (41 * (25 - k))]), [k, 25 - k], 0
    ).astype("f")
    reset(e, x[j])
    _, goal = play(e, goal_cmd)
    aim = e.render().copy()
    assert not any(e.eval_state(goal, row)[0] for row in x)
    return x, goal, aim, v, n, goal_cmd


def bank(i, v, n, ref):
    rng = np.random.default_rng([940013, i])
    out = [*ref, np.zeros((5, 2), "f")]
    for _ in range(7):
        out.append(
            np.tile(
                (rng.uniform(0.19, 0.69) * v + rng.uniform(-0.28, 0.28) * n), (5, 1)
            )
        )
    for l in range(6):
        out.append(ref[l % 2] + rng.normal(0, [0.035, 0.09, 0.18][l // 2], size=(1, 2)))
    return np.asarray(out, dtype="f")
