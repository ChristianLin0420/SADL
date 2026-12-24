"""Prediction and scoring see latent frames and commands only."""

from .data import *
from .train import projection
from mh_peira_svreg.adaptive import fit_switch, branches, score, features, expit
import pandas as pd

METHODS = ["A", "E", "H1", "spectral", "CPA"]
norm = lambda x: np.linalg.norm(x, axis=-1)


def representation(z, y):
    t = np.c_[y[:, :4], np.sin(y[:, 4]), np.cos(y[:, 4])]
    return t


def metrics(z, y):
    train = z[512:768].reshape(-1, z.shape[-1])
    test = z[1280:].reshape(-1, z.shape[-1])
    a, b = [representation(None, x.reshape(-1, 7)) for x in [y[512:768], y[1280:]]]
    mu = train.mean(0)
    sd = train.std(0).clip(1e-7)
    x = (train - mu) / sd
    w = np.linalg.solve(x.T @ x + np.eye(len(mu)), x.T @ (a - a.mean(0)))
    pred = (test - mu) / sd @ w + a.mean(0)
    r = 1 - np.square(pred - b).mean(0) / b.var(0)
    eig = np.linalg.eigvalsh(np.cov(test.T)).clip(1.0e-15)
    eig /= eig.sum()
    return dict(
        pusher=r[:2].mean(),
        block=r[2:4].mean(),
        rotation=r[4:].mean(),
        rank=np.exp(-eig @ np.log(eig)),
        scale=norm(test - test.mean(0)).mean(),
    )


@torch.no_grad()
def native(net, z, observed, u):
    n, k = u.shape[:2]
    x = torch.tensor(z[:, :3], device="cuda", dtype=torch.float32).repeat_interleave(
        k, 0
    )
    inp = np.concatenate(
        [np.repeat(observed[:, :2], k, axis=0), u.reshape(n * k, 5, 5, 2)], axis=1
    )
    ac = torch.tensor(inp.reshape(n * k, 7, 10), device="cuda", dtype=torch.float32)
    for i in range(5):
        a = net.action_encoder(ac[:, i : i + 3])
        pred = net.predict(x[:, -3:], a)[:, -1:]
        x = torch.cat([x, pred], 1)
    return norm(x[:, -1].cpu().numpy().reshape(n, k, 192) - z[:, None, -1])


def direct(obs, u):
    mu, q = projection(obs, 24)
    z = (obs - mu) @ q
    x = np.concatenate([z[:, :-1], u], axis=-1).reshape(-1, 26)
    y = z[:, 1:].reshape(-1, 24)
    r = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    w = np.linalg.eigh(r.T @ r)[1][:, :8]
    return q @ w


def travel_reference(z, cmd, a):
    mu, q = projection(z[:512])
    x = (z - mu) @ q
    idx = x[:512]
    h = np.concatenate([idx[:, :-1], cmd[:512]], axis=-1).reshape(-1, 10)
    reg = np.linalg.lstsq(h, idx[:, 1:].reshape(-1, 8), rcond=None)[0]
    state = x[1280:, None, 2]
    cur = state
    for action in a.transpose(2, 0, 1, 3):
        cur = cur @ reg[:-2] + action @ reg[-2:]
    basis = np.linalg.svd(reg[-2:], full_matrices=False)[2]
    return norm((cur - state) @ basis.T)


def switch(z, cmd, a, q):
    mu = z[:512].mean((0, 1))
    par = fit_switch(z[:512] - mu, cmd[:512], q.T)
    x = z[1280:, 2] - mu
    goal = z[1280:, -1] - mu
    decisions = {}
    for constant in [False, True]:
        end, p = branches(par, x, a, constant)
        decisions["constant" if constant else "switch"] = score(
            par, x, goal[None], end, p, 0.0
        )[0]
    gate = expit(features(x @ par["w"].T) @ par["b"])
    return decisions, par, gate


def run(phase):
    start(phase)
    data = np.load(R / "data.npz")
    cmd = data["cmd"]
    info = json.loads((D / "split.json").read_text())
    bank = np.load(D / "bank.npz")
    assert np.array_equal(data["ids"][1280:], bank["episodes"])
    u = (bank["commands"] - info["mean"]) / info["std"]
    a = u.mean(3)
    act = cmd.mean(2)
    for s in SEEDS:
        ref = D / f"ref_{s}.npz"
        for key in (["A", "E"] if phase == "frozen_heads" else METHODS[2:]):
            tag = f"{s}_{key}"
            out = D / f"scores_{tag}.npz"
            if out.exists():
                continue
            if key not in ["A", "E"]:
                while not (D / f"{tag}.json").exists():
                    time.sleep(2)
            tic = time.time()
            z = np.load(R / (tag + ".npy")).astype(float)
            values = {"native": native(model(s, key), z[1280:], cmd[1280:], u)}
            if key == "A":
                np.savez(ref, move=travel_reference(z, act, a), native=values["native"])
            parlist = {}
            for rep, q in [
                ("primary", projection(z[:512])[1]),
                ("direct", direct(z[:512], act[:512])),
            ]:
                scores, par, g = switch(z, act, a, q)
                if rep == "primary":
                    values.update(scores)
                else:
                    values["direct"] = scores["switch"]
                parlist.update({rep + "_" + k: v for k, v in par.items()})
                parlist[rep + "_gate"] = g
            assert all(np.isfinite(v).all() for v in values.values())
            audit = metrics(z, data["state"])
            dump(
                D / f"audit_{tag}.json",
                dict(
                    **audit,
                    feature_sha=sha(R / (tag + ".npy")),
                    gate_mean=float(parlist["primary_gate"].mean()),
                    gate_std=float(parlist["primary_gate"].std()),
                    training_mass=float(parlist["primary_mass"]),
                    gain=float(parlist["primary_gain"]),
                ),
            )
            np.savez_compressed(out, **values, **parlist)
            print(tag, round(time.time() - tic, 2), flush=True)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
