"""Fixed validation scoring. Read a checkpoint only after the training receipt is present."""

from .train import *
from types import SimpleNamespace
from experiments.cpa_decision import fit as f
from experiments.cpa_timing.score import fixed
from .cache import visible

KEYS = "B A EC EF TEC TEF C F N W P Q U V Y D H S".split()
OUT = J / "score"


def loadnet(s, k):
    net = core.pilot_model(core.pilot_cell(s, 64), 10)[0].cuda()
    model = torch.load(cp(s, k), map_location="cpu", weights_only=False)["model"]
    model.pop("gate", None)
    net.load_state_dict(model)
    net.requires_grad_(False).eval()
    if k in ("P", "Q"):
        before = teacher(s, "B")
        old = net.encode

        def encode(inp):
            x = inp["pixels"]
            row = old(inp)
            ref = before.encode({"pixels": x})["emb"]
            row["emb"] = preserve(ref, row["emb"])
            return row

        net.encode = encode
    return net


def response_metrics(s, k, z, data, source):
    def commands(d):
        a = d["actions"]
        return np.concatenate(
            [
                a.reshape(len(a), 32, -1),
                a.cumsum(2)[:, :, 4::5].reshape(len(a), 32, -1),
            ],
            -1,
        )

    def norm(a, b):
        dims = tuple(range(a.ndim - 1))
        return torch.as_tensor(
            ((b - a.mean(dims)) / a.std(dims, ddof=1).clip(0.01)).clip(-5, 5),
            device="cuda",
            dtype=torch.float32,
        )

    net = Response(8).cuda().eval()
    net.load_state_dict(
        torch.load(F / f"{s}_{k}_readout.pt", weights_only=False)["weights"]
    )
    with torch.no_grad():
        pred = net(
            torch.as_tensor(z, device="cuda", dtype=torch.float32),
            norm(commands(source), commands(data)),
        )
        target = norm(response(source), response(data))
        e = pred - target
        a = e - e.mean(2, keepdim=True)
        return (
            torch.stack(
                [q.square().mean((1, 2)) for q in (a, a - a.mean(1, keepdim=True))], 1
            )
            .cpu()
            .numpy()
        )


def paired(s, k, net, d, w, source):
    x = np.concatenate([d["x"], d["aim"][:, None], d["alt"]], 1)
    z = (
        probes.features(net, x.reshape(-1, 224, 224, 3))[0]
        .reshape(len(x), 5, 192)
        .astype("f")
    )
    b = dict(
        actions=d["actions"].repeat(2, axis=0),
        context=np.zeros((len(x) * 2, 10, 2), "f"),
    )

    def apply(v):
        zz = np.stack([v] * 3 + [np.repeat(z[:, 2:3], 2, axis=1)], axis=2).reshape(
            -1, 4, 192
        )
        return fixed(w, b, zz).reshape(len(x), 2, 32)

    current = z[:, :2]
    normal = apply(current)
    out = {"score": normal, "shift": apply(z[:, 3:])}
    np.testing.assert_allclose(apply(current[:, ::-1]), normal[:, ::-1], atol=2e-6)
    for name, idx in [
        ("pose", slice(32, 64)),
        (
            "control",
            np.random.default_rng(7520).choice(np.arange(64, 192), 32, replace=False),
        ),
        ("pusher", slice(0, 16)),
    ]:
        v = current.copy()
        v[:, :, idx] = current[:, ::-1, idx]
        out[name] = apply(v)
    if k in ("C", "F", "N", "W", "P", "Q", "Y", "D", "EC", "EF", "RC", "RF"):
        out["response"] = response_metrics(s, k, z[:, :3], d, source)
    return out


def main(g):
    f.T = 128
    pair = [7520 + g, 7522 + g]
    OUT.mkdir(exist_ok=True)
    receipt(pair[0], "score")
    probes.D.mkdir(exist_ok=True)
    bank = probes.prepare(core.Bank(dev=True))
    alt = (*bank[:4], dict(np.load(R / "new_sweeps.npz")))
    fit = dict(np.load(f.D / "fit.npz"))
    val = dict(np.load(R / "val.npz"))
    frames = np.stack(
        [
            np.load(folder / f"frame{i}.npy")
            for folder, ids in [(f.R, range(768)), (R, range(40000, 40128))]
            for i in ids
        ]
    ).reshape(-1, 8, 224, 224, 3)
    fingerprint = hashlib.sha256(frames.tobytes()).hexdigest()
    source = dict(np.load(R / "train.npz"))
    panels = {a: dict(np.load(R / f"{a}.npz")) for a in ["rotation", "translation"]}
    todo = [(s, k) for k in KEYS + ["actions", "rgb"] for s in pair]
    while todo:
        for s, k in list(todo):
            final = OUT / f"{s}_{k}.json"
            file = final.with_suffix(".npz")
            if final.exists():
                assert digest(file) == read(final)["sha"]
                todo.remove((s, k))
                continue
            t = time.monotonic()
            info = dict(seed=s, key=k, frames=fingerprint)
            visual = k not in ("rgb", "actions")
            z = None
            if visual:
                path = J / f"{s}_{k}.json"
                if not path.exists():
                    continue
                assert read(path)["sha"] == digest(cp(s, k))
                net = loadnet(s, k)
                tmp = SimpleNamespace(
                    model=net,
                    i=768 if k == "A" else 1024 if k in ("B", "EC", "EF") else 1280,
                    k="H",
                )
                info["probe"] = probes.measure(tmp, bank)
                info["alt"] = probes.measure(tmp, alt)
                print(
                    "probe",
                    s,
                    k,
                    np.mean(info["probe"]["Z"]["rotation"]["error"]),
                    flush=True,
                )
                z = core.extract(net, frames).reshape(-1, 4, 192)
            elif k == "rgb":
                z = np.concatenate([f.rgb(fit), f.rgb(val)])
            cal, score, loss, w = f.train_head(s, fit, val, z)
            out = dict(
                sw=score[:, :, 0], constant=score[:, :, 3], motion=score[:, :, 12]
            )
            if visual:
                if k == "B":
                    core.atomic_torch(F / f"{s}_head.pt", w)
                out["fixed"] = fixed(
                    torch.load(F / f"{s}_head.pt", weights_only=True), val, z[768:]
                )
                if k == "B":
                    np.testing.assert_allclose(out["fixed"], out["sw"], atol=2e-6)
                for axis, d in panels.items():
                    for item, scores in paired(s, k, net, d, w, source).items():
                        out[axis + "_" + item] = scores
                del net
            assert all(np.isfinite(q).all() for q in out.values())
            np.savez_compressed(file, **out)
            write(
                final,
                dict(
                    **info,
                    loss=loss,
                    seconds=time.monotonic() - t,
                    peak=torch.cuda.max_memory_allocated(),
                    sha=digest(file),
                ),
            )
            todo.remove((s, k))
            print("scored", s, k, round(time.monotonic() - t, 2), flush=True)
        if todo:
            time.sleep(4)


if __name__ == "__main__":
    main(int(sys.argv[1]))
