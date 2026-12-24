from .cache import Data, T, DATA
from experiments.cpa_feedback.exposure import (
    regularizer,
    pix,
    pilot_predict,
    instantiate,
    mean,
    std,
    A,
)
import torch, shutil, sys, time, numpy as np, json, subprocess, os


def receive(tag):
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    dev = os.environ["CUDA_VISIBLE_DEVICES"]
    uid = subprocess.check_output(
        ["nvidia-smi", "-i", dev, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    assert uid.lower().replace("gpu-", "") == str(
        torch.cuda.get_device_properties(0).uuid
    ).lower().replace("gpu-", "")
    (T / f"{tag}.json").write_text(
        json.dumps([dev, uid, torch.__version__, os.getpid()])
    )


def model(seed):
    torch.manual_seed(seed)
    return instantiate(json.loads((A / "config.json").read_text())).cuda().train()


def task(m, reg, x, a, step, seed):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = m.encode(dict(pixels=x))
        z = v["emb"]
        enc = m.action_encoder(torch.cat([a[:, 1:], a[:, :8]], 1))
        ctx = torch.cat([z[:, i : i + 3] for i in range(5)])
        ac = torch.cat([enc[:, i : i + 3] for i in range(5)])
        r = m.predictor(ctx, ac)
        proj = m.pred_proj(r.flatten(0, 1)).reshape_as(r).chunk(5)
        pred = torch.cat([proj[0]] + [p[:, -1:] for p in proj[1:]], 1)
        u = z[:, :-1]
        prev = enc[:, 8:15]
        y, l = m.intent_actor(
            torch.cat([u, u]),
            torch.cat([z[:, 1:] - u, z[:, -1:].detach() - u]),
            torch.cat([prev, prev]),
        )
    mse = (pred.float() - z[:, 1:].float()).square().mean()
    nll = 0.5 * (
        (y.float() - a[:, 1:8].repeat(2, 1, 1)).square() * (-2 * l.float()).exp()
        + 2 * l.float()
    )
    local, goal = [t.mean() for t in nll.chunk(2)]
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed + 1000000 + step)
        vreg = reg(v["h_cls"].float(), z.float().transpose(0, 1))["loss"]
    loss = mse + 0.1 * local + 0.05 * goal + vreg
    return loss, z.float(), torch.stack([loss, mse, local, goal, vreg]).detach()


def batch(d, idx):
    frames = d.read(idx[:, None] + np.arange(8) * 5)
    a = (d.actions(idx) - mean) / std
    return (
        torch.from_numpy(frames).pin_memory(),
        torch.from_numpy(a.reshape(-1, 9, 10)).float(),
        idx,
    )


def get(b):
    x, a, i = b
    return pix(x.cuda(non_blocking=True)).view(-1, 8, 3, 224, 224), a.cuda(), i


def smoke(j, n):
    receive("smoke" + str(j))
    d = Data()
    m = model(9600 + j)
    reg = regularizer()
    import h5py

    idx = np.arange(12) * 50
    assert np.array_equal(d.read(idx), h5py.File(DATA)["pixels"][idx])
    print(len(d.index), len(d.train))
    for z in range(6):
        ix = (
            d.index[:256]
            if z < 1
            else np.random.default_rng(z).choice(d.index, 256, False)
        )
        b = batch(d, ix)
        start = time.time()
        m.zero_grad(set_to_none=True)
        x, a, _ = get(b)
        loss, emb, vals = task(m, reg, x, a, z, 9600 + j)
        loss.backward()
        print(
            z,
            vals.tolist(),
            torch.cuda.max_memory_allocated() / 1e9,
            time.time() - start,
        )
        del loss, x, emb


if __name__ == "__main__":
    smoke(*map(int, sys.argv[1:]))
