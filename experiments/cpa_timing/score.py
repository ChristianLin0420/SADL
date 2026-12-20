"""Fit the locked decision system from the archived starts. Evaluate fresh and replication together."""

from .core import *
from .train import verify
from experiments.cpa_decision import fit as f
from experiments.cpa_decision.tasks import distances
from experiments.cpa_decision.analysis import rank_auc
from torch import nn


@torch.no_grad()
def fixed(weights, test, z):
    x = f.features(test["actions"], test["context"], z)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, 7),
    ).cuda()
    net.load_state_dict(weights["model"])
    x = torch.as_tensor(x, device="cuda", dtype=torch.float32)
    o = net(
        ((x - weights["mu"]) / weights["sd"]).clamp(-6, 6).reshape(-1, x.shape[-1])
    ).sigmoid()
    return (
        ((1 - o[:, 6]) * o[:, 0] + o[:, 6] * o[:, 3]).reshape(len(x), -1).cpu().numpy()
    )


def load():
    f.T = 768
    manifest = read(D / "bank.json")
    for path, key in manifest["files"].items():
        assert sha(Path(path)) == key
    fit = dict(np.load(f.D / "fit.npz"))

    def combine(name):
        a, b = [dict(np.load(p / name)) for p in (R, f.D)]
        return {k: np.concatenate([a[k], b[k]]) for k in a}

    test = combine("test.npz")
    truth = combine("test_truth.npz")
    groups = [
        [f.R / f"frame{i}.npy" for i in range(1024)],
        [R / f"frame{i}.npy" for i in range(20000, 20512)],
    ]
    for key, paths in zip(("prior", "fresh"), groups):
        h = hashlib.sha256()
        for p in paths:
            h.update(p.read_bytes())
        assert h.hexdigest() == manifest[key]
    paths = groups[0][:768] + groups[1] + groups[0][768:]
    frames = np.stack([np.load(p) for p in paths]).reshape(-1, 8, 224, 224, 3)
    meta = read(f.D / "tasks.json")
    return meta, fit, test, truth, frames


def make(s, k, inputs, net=None):
    meta, fit, test, truth, frames = inputs
    z = None
    data = {}
    audit = {}
    if net is not None:
        z = extract(net, frames).reshape(-1, 4, 192)
        data["z"] = z
        data["calnative"] = f.evaluate(net, z[576:768], fit, slice(576, None), meta)
        data["native"] = f.evaluate(net, z[768:], test, slice(None), meta)
    elif k == "rgb":
        z = np.concatenate([f.rgb(fit), f.rgb(test)])
    cal, score, loss, w = f.train_head(s, fit, test, z)
    if net is not None:
        audit = f.protect(
            cal[:, :, 0], data["calnative"].argmin(1), fit["labels"][576:, :, 0]
        )
        if k in ("CE", "CL", "HC"):
            h = w if k == "HC" else torch.load(R / f"{s}_HC_head.pt", weights_only=True)
            data["fixed"] = fixed(h, test, z[768:])
            if k == "HC":
                np.testing.assert_allclose(data["fixed"], score[:, :, 0], atol=2e-6)
    paired = R / "paired.npz"
    assert sha(paired) == read(D / "paired.json")["sha"]
    stimuli = dict(np.load(paired))
    if net is not None or k == "actions":
        code = (
            extract(net, stimuli["frames"].reshape(-1, 8, 224, 224, 3)).reshape(
                -1, 4, 192
            )
            if net is not None
            else None
        )
        out = fixed(w, stimuli, code)
        diff = out[::2] - out[1::2]
        ix = out.argmax(1)
        audit.update(
            paired_rms=float(np.sqrt((diff**2).mean())),
            paired_change=float(np.mean(ix[::2] != ix[1::2])),
            paired_success=float(stimuli["target"][np.arange(48), ix].mean()),
        )
        data["paired"] = out
    return dict(cal=cal, score=score, **data), dict(**audit, loss=loss), w


def main():
    init("score")
    inputs = load()
    meta, fit, test, truth, frames = inputs
    np.savez_compressed(D / "endpoints.npz", **truth)
    for s in SEEDS:
        for k in ["HC", *[m for m in PAIR if m != "HC"], "actions", "rgb"]:
            tag = f"{s}_{k}"
            path = D / (tag + "_head.json")
            cache = R / (tag + "_head.npz")
            wt = R / (tag + "_head.pt")
            if path.exists():
                info = read(path)
                assert info["weights"] == sha(wt) and info["scores"] == sha(cache)
                continue
            net = None
            if k in PAIR:
                assert verify(s, k)
                net = pilot_model(pilot_cell(s, 256), 10)[0].cuda()
                net.load_state_dict(torch.load(R / (tag + ".pt"), weights_only=True))
                net.eval()
            data, audit, w = make(s, k, inputs, net)
            assert all(np.isfinite(v).all() for v in data.values())
            atomic_torch(wt, w)
            np.savez_compressed(cache, **data)
            atomic_json(path, dict(weights=sha(wt), scores=sha(cache), **audit))
            print("score", tag, flush=True)
    compact(inputs)


def compact(inputs):
    meta, _, test, truth, _ = inputs
    episodes = read(D / "bank.json")["episodes"] + meta["episodes"][768:]
    assert len(set(episodes)) == 768
    y = truth["outcomes"]
    moved = distances(y, truth["initial"][:, None])[..., 3] > 5
    rows = []
    cols = {}
    idx = np.arange(768)
    for s in SEEDS:
        for k in [*PAIR, "actions", "rgb"]:
            tag = f"{s}_{k}"
            data = np.load(R / (tag + "_head.npz"))
            a = data["score"]
            q = a[:, :32, 0]
            choices = dict(
                switch=q.argmax(1),
                constant=a[:, :32, 3].argmax(1),
                moving=q[:, 1:].argmax(1) + 1,
                random=a[:, 32:, 0].argmax(1) + 32,
            )
            if "native" in data:
                choices["native_random"] = data["native"][:, 32:].argmin(1) + 32
                ref = data["native"][:, :32].argmin(1)
                cut = read(D / (tag + "_head.json"))["threshold"]
                choices.update(
                    native=ref,
                    protected=np.where(
                        q.max(1) - q[idx, ref] > cut, choices["switch"], ref
                    ),
                )
            if "fixed" in data:
                choices["fixed"] = data["fixed"][:, :32].argmax(1)
            for rule, ix in choices.items():
                cols.setdefault((k, rule), []).append(ix)
            for split, sl in (("fresh", slice(512)), ("replication", slice(512, None))):
                v = q[sl, 1:]
                ok = y[sl, 1:32, 9].astype(bool)
                # Half credit for ties inside a start with both successful and failed candidates.
                diff = v[:, :, None] - v[:, None, :]
                pairs = ok[:, :, None] & ~ok[:, None, :]
                valid = pairs.any((1, 2))
                rank = ((1.0 * (diff > 0) + 0.5 * (diff == 0)) * pairs).sum((1, 2))[
                    valid
                ] / pairs.sum((1, 2))[valid]
                rows.append(
                    dict(
                        seed=s,
                        arm=k,
                        split=split,
                        rank=float(rank.mean()),
                        eligible=int(valid.sum()),
                        motion=rank_auc(a[sl, :32, 12], moved[sl, :32]),
                        brier=float(np.mean((q[sl] - y[sl, :32, 9]) ** 2)),
                    )
                )
    np.savez_compressed(
        D / "choices.npz",
        episode=episodes,
        columns=list(cols),
        choices=np.stack(list(cols.values())).astype("uint8"),
    )
    atomic_json(D / "ranking.json", rows)


if __name__ == "__main__":
    main()
