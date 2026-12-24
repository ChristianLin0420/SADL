"""Group-split comparisons, including endpoint substitutions. Inputs always share the action menu."""

from pathlib import Path
import os, sys, time, subprocess, json
import torch
import numpy as np
from torch import nn

R = Path("/dev/shm/agent2_fb14")
T = R / "continuation"
cols = [0, 1, 2, 3, 4, 8, 10, 14]


def mark(tag):
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    dev = os.environ["CUDA_VISIBLE_DEVICES"]
    uid = subprocess.check_output(
        ["nvidia-smi", "-i", dev, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    assert uid[4:].lower() == str(
        torch.cuda.get_device_properties(0).uuid
    ).lower().replace("gpu-", "")
    (T / f"{tag}.json").write_text(
        json.dumps(
            dict(device=dev, uuid=uid, pid=os.getpid(), torch=str(torch.__version__))
        )
    )


def own(a, k):
    if k:
        return np.stack([a[::2, :15], a[1::2, 15:]], 1).reshape(16, 15, *a.shape[2:])
    return a


def load(k, b):
    name = f"{k}_{b:03d}.npz"
    v = dict(np.load(R / "escape/cache" / name))
    with np.load(R / "escape/blocks" / name) as d:
        v["prev"] = d["prev"]
        h = own(d["hit"], k)
        assert np.array_equal(v["y"], h.any(-1))
        v["h"] = h[:, :, 0] > 0
        v["st"] = own(d["st"].reshape(16, -1, 7), k)
    return {
        key: v[key][:, cols] if key in ["p", "t", "y", "h", "st", "a"] else v[key]
        for key in ["prev", "z", "im", "a", "p", "t", "y", "h", "st", "g", "x"]
    }


def blockdata():
    ds = [load(k, b) for k in range(2) for b in range(80 * (k + 1))]
    return {
        key: torch.as_tensor(
            np.concatenate([d[key] for d in ds]), device="cuda", dtype=torch.float32
        )
        for key in ds[0]
    }


def split(fold):
    roots = torch.arange(1280, device="cuda")
    if fold == 5:
        train = roots < 1024
        test = ~train
    else:
        train = (roots < 1024) & (roots % 5 != fold)
        test = (roots < 1024) & (roots % 5 == fold)
    tr = roots[train]
    return tr, torch.cat([test, test.repeat_interleave(2)]).nonzero().flatten()


def state(x):
    return torch.cat(
        [x[..., :4] / 256 - 1, x[..., 4:5].sin(), x[..., 4:5].cos(), x[..., 5:] / 256],
        -1,
    )


def inputs(d, key):
    z = d["z"]
    n = len(z)
    # Equal-size alternative pathways. The base duplicates the code with no extra information.
    vis = (d["im"] - 1) * 4 if key in ("visual", "pixels") else z.repeat(1, 1, 4)
    if key in ("repeat", "token", "history", "oracle_start"):
        vis = torch.cat([z[:, :1], z], 1).repeat(1, 1, 4)
        if key == "history":
            vis = d["tok"]
        if key == "token":
            vis = d["tok"][:, [1, 1, 2]]
        if key == "oracle_start":
            vis = vis.clone()
            vis[:, 0, :16] = torch.cat([state(d["x"]), state(d["g"])], 1)
    z0 = z if key != "pixels" else torch.zeros_like(z)
    ctx = torch.cat([z0.flatten(1), vis.flatten(1), d["prev"].flatten(1) * 3], 1)
    a = d["a"].flatten(2) * 4
    e = d["t"] if key in ("true", "true_hit") else d["p"]
    if key in ("code", "pixels"):
        e = torch.zeros_like(e)
    hit = d["h"] if key.endswith("_hit") else torch.zeros_like(d["h"])
    st = state(d["st"])
    g = state(d["g"])[:, None].expand_as(st)
    phys = (
        torch.cat([st, g, st - g], -1)
        if key.startswith("state")
        else torch.zeros((n, 8, 24), device=z.device)
    )
    sq = lambda x: x.square().mean(-1, keepdim=True)
    u = e - z0[:, 1:]
    p = torch.cat([e, u, sq(u), sq(e - z0[:, :1]), phys, hit[..., None]], 2)
    return ctx, a, p


class Net(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.enc = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(x.size(-1), 128),
                    nn.LayerNorm(128),
                    nn.GELU(),
                    nn.Linear(128, 64),
                )
                for x in args
            ]
        )
        self.read = nn.Sequential(nn.Linear(322, 128), nn.GELU(), nn.Linear(128, 2))

    def forward(self, args):
        c, a, p = [f(x) for x, f in zip(args, self.enc)]
        c = c[:, None]
        return self.read(
            torch.cat(
                [
                    a,
                    p,
                    c * a,
                    c * p,
                    a * p,
                    args[-1][:, :, -1:],
                    args[-1][:, :, 384:385],
                ],
                -1,
            )
        )


def center(x):
    return x - x.mean(1, keepdim=True)


def run(worker, n, rich=False):
    pref = "r" if rich else "s"
    mark(f"{pref}creen{worker}")
    d = blockdata()
    if rich:
        d["tok"] = torch.as_tensor(
            np.concatenate(
                [
                    np.load(T / f"token{k}_{b:03d}.npy")
                    for k in range(2)
                    for b in range(80 * (k + 1))
                ]
            ),
            device="cuda",
        )
    for i in range(worker, 36, n):
        fold = i % 6
        seed = 3072 + (i // 6) % 3
        centered = i // 18
        tr, te = split(fold)
        path = T / f"out/{pref}{i:02d}.npz"
        if path.exists():
            continue
        start = time.time()
        out = dict(y=d["y"][te], h=d["h"][te], te=te)
        for key in (
            ["repeat", "token", "history", "oracle_start"]
            if rich
            else [
                "base",
                "visual",
                "true",
                "base_hit",
                "true_hit",
                "state",
                "state_hit",
                "code",
                "pixels",
            ]
        ):
            args = inputs(d, key)
            torch.manual_seed(seed)
            net = Net(args).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=0.001, fused=True)
            for j in range(256):
                v = tr[torch.randint(len(tr), (64,), device="cuda")]
                pair = 1280 + v[32:] * 2
                ix = torch.cat([v[:32], pair, pair + 1])
                y = d["y"][ix]
                s, h = net([x[ix] for x in args]).unbind(-1)
                er = s - y
                loss = (
                    center(er).square().mean() + 0.1 * er.square().mean()
                    if centered
                    else er.square().mean()
                )
                loss = loss + 0.2 * (h - d["h"][ix]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
            with torch.no_grad():
                out[key] = net([x[te] for x in args])
                if key in ("true", "base"):
                    out["cross_" + key] = net(
                        [x[te] for x in inputs(d, "base" if key == "true" else "true")]
                    )
            if key in ("base", "visual") and fold == 5 and centered:
                torch.save(net.state_dict(), T / f"out/{key}{seed}.pt")
        assert all(t.isfinite().all() for t in out.values())
        np.savez_compressed(path, **{k: x.cpu().numpy() for k, x in out.items()})
        print(i, time.time() - start)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
