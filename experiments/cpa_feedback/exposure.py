from .common import *
from engine import pilot_predict
from module import SIGReg
from collapse_study import CanonicalCapacityMatching


def setup():
    data = np.load("runs/visual/data.npz")
    a = data["a"][:1024]
    X = np.load("runs/visual/frames.npy", mmap_mode="r")
    train = torch.tensor(X[:1024], device="cuda")
    t = torch.tensor((a - mean) / std, device="cuda").reshape(-1, 7, 10)
    return data, train, t, X


def pix(x):
    x = x.permute(0, 3, 1, 2).float() / 255
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


def regularizer():
    return CanonicalCapacityMatching(
        SIGReg(knots=17, num_proj=1024),
        output_weight=0.015,
        bridge_weight=0.01,
        ridge=1e-3,
        snr=9.0,
        mode="reference_excitation_free_energy",
        demand_alpha=0.5,
    ).cuda()


def base(model, train, actions, idx, reg):
    x = pix(train[idx].flatten(0, 1)).reshape(-1, 8, 3, 224, 224)
    a = actions[idx]
    zero = torch.tensor(np.tile(-mean / std, 5), device="cuda").expand(len(idx), 1, 10)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.encode(dict(pixels=x))
        z = out["emb"]
        pred = pilot_predict(model, z, a)
        prev = model.action_encoder(torch.cat([zero, a[:, :-1]], 1))
        u = z[:, :-1]
        local = z[:, 1:] - u
        goal = z[:, -1:].detach() - u
        m, l = model.intent_actor(
            torch.cat([u, u]), torch.cat([local, goal]), torch.cat([prev, prev])
        )
    p = (pred.float() - z[:, 1:].float()).square().mean()
    nll = 0.5 * (
        (m.float() - a.repeat(2, 1, 1)).square() * (-2 * l.float()).exp()
        + 2 * l.float()
    )
    l1, l2 = [q.mean() for q in nll.chunk(2)]
    v = reg(out["h_cls"].float(), z.float().transpose(0, 1))["loss"]
    return p + 0.1 * l1 + 0.05 * l2 + v, torch.stack([p, l1, l2, v]).detach()


@torch.no_grad()
def probe(model, data, X, name):
    model.eval()

    def encode(x):
        x = x.reshape(-1, 224, 224, 3)
        return np.concatenate(
            [
                code(model, x[j : j + 192].copy()).cpu().numpy()
                for j in range(0, len(x), 192)
            ]
        ).astype("d")

    z = encode(X[1024:1280])
    s = data["state"][1024:1280].reshape(-1, 7)
    y = np.c_[s[:, :4], np.sin(s[:, 4]), np.cos(s[:, 4])]
    Z = (z - z.mean(0)) / z.std(0).clip(1e-8)
    W = (
        np.linalg.solve(Z.T @ Z + np.eye(192), Z.T @ (y - y.mean(0)))
        / z.std(0).clip(1e-8)[:, None]
    )
    bank = np.load("runs/cross/new_sweeps.npz")
    result = {}
    for j, t in enumerate(["agent", "block", "rotation"]):
        q = encode(bank[t])

        def diff(a):
            v = a[:, j * 2 : j * 2 + 2].reshape(24, 41, 2)
            return v - v[:, :1]

        r = diff(q @ W)
        v = diff(bank[t + "y"])
        result[t] = np.linalg.norm(r - v, axis=(1, 2)) / np.linalg.norm(v, axis=(1, 2))
    zz = encode(X[1280:]).reshape(-1, 8, 192)
    a = data["a"][1280:]
    out = raw(
        model,
        torch.tensor(zz[:, 1], device="cuda", dtype=torch.float32),
        torch.tensor(zz[:, 6], device="cuda", dtype=torch.float32),
        a[:, 0],
    )
    result["bc"] = np.mean(abs(out - a[:, 1]), axis=(1, 2))
    result["rank"] = np.exp(
        -np.sum(
            (lambda p: p * np.log(p + 1e-20))(
                (lambda w: w / w.sum())(np.linalg.svd(Z, compute_uv=False))
            )
        )
    )
    np.savez_compressed(D / f"{name}.npz", **result)
    print(
        name,
        "probe",
        {k: round(float(np.mean(v)), 4) for k, v in result.items()},
        flush=True,
    )


def run(seed, arm):
    receipt(f"exp{seed}_{arm}")
    model = load(seed)
    data, train, t, X = setup()
    tag = f"exp{seed}_{arm}"
    speed = np.linalg.norm(data["a"][:1024], axis=-1).sum((1, 2))
    group = (
        np.argsort(speed)[-256:]
        if arm == "press"
        else np.random.default_rng(seed).permutation(1024)[:256]
    )
    motion = np.linalg.norm(
        np.diff(data["state"][group, :, :4], axis=1).reshape(-1, 7, 2, 2), axis=-1
    ).sum(1)
    np.savez(
        D / f"{tag}_selection.npz",
        ids=data["ids"][group],
        motion=motion,
        command=speed[group],
    )
    if arm == "press":
        probe(model, data, X, tag + "_0")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.001)
    reg = regularizer()
    logs = []
    start = time.time()
    for i in range(160):
        torch.manual_seed(seed * 10000 + i)
        idx = np.random.default_rng(910000 * seed + i).choice(
            group if i < 96 else 1024, 32, replace=False
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        loss, m = base(model, train, t, idx, reg)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        logs.append([*m.cpu().tolist(), float(grad)])
        if i % 16 == 0:
            print(tag, i, logs[-1], time.time() - start, flush=True)
        if i + 1 in [96, 160]:
            key = f"{tag}_{i+1}"
            torch.save(model.state_dict(), R / f"{key}.pt")
            np.save(D / f"{tag}_loss.npy", np.array(logs))
            probe(model, data, X, key)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
