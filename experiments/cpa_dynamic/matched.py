"""Additional control for diverged parents. Read-only with respect to the pilot."""

from .pilot import *
from experiments.cpa_decision import fit as f
from experiments.cpa_timing.score import fixed


def main(s):
    report = read(T / f"{s}_pilot.json")
    assert report["complete"]
    b = report["blocks"][1]
    parent = b["parents"]["C"]
    match = next(
        (
            k
            for k, d in report["trials"].items()
            if d.get("parent") == parent and d["supervise"] and not np.any(d["mask"])
        ),
        None,
    )
    if match:
        atomic_json(T / f"{s}_matched.json", dict(parent=parent, reuse=match))
        return
    r = setup(s, "matched")
    r.restore(path(s, parent))
    assert r.i == 2432
    r.supervise = True
    r.branch("H")
    then = time.monotonic()
    r.run(2560)
    seconds = time.monotonic() - then
    cp = path(s, "matched")
    r.save(cp)
    bank = probes.prepare(r.b)
    alt = (*bank[:4], dict(np.load(R / "new_sweeps.npz")))
    rx = r.targets.risks(r)
    out = dict(
        parent=parent,
        reuse=None,
        sha=sha(cp),
        seconds=seconds,
        risk={k: float(v.mean()) for k, v in rx.items()},
        physical=probes.measure(r, bank),
        shifted=probes.measure(r, alt),
    )
    f.T = 128
    fit = dict(np.load(f.D / "fit.npz"))
    val = dict(np.load(R / "val.npz"))
    meta = read(f.D / "tasks.json")
    frames = np.stack(
        [
            np.load(folder / f"frame{i}.npy")
            for folder, indices in [(f.R, range(768)), (R, range(30000, 30128))]
            for i in indices
        ]
    ).reshape(-1, 8, 224, 224, 3)
    assert (
        hashlib.sha256(frames.tobytes()).hexdigest()
        == read(T / f"{s}_scoring.json")["frames"]
    )
    z = extract(r.model, frames).reshape(-1, 4, 192)
    calnative = f.evaluate(r.model, z[576:768], fit, slice(576, None), meta)
    native = f.evaluate(r.model, z[768:], val, slice(None), meta)
    cal, score, loss, w = f.train_head(s, fit, val, z)
    safety = f.protect(cal[:, :, 0], calnative.argmin(1), fit["labels"][576:, :, 0])
    transfer = fixed(
        torch.load(R / f"{s}_reference_head.pt", weights_only=True), val, z[768:]
    )
    out.update(safety=safety, loss=loss, peak=torch.cuda.max_memory_allocated())
    np.savez_compressed(
        T / f"{s}_matched.npz",
        sw=score[:, :, 0],
        constant=score[:, :, 3],
        motion=score[:, :, 12],
        native=native,
        fixed=transfer,
        **{"risk_" + k: v for k, v in rx.items()},
    )
    atomic_json(T / f"{s}_matched_updates.json", r.logs[-128:])
    atomic_json(T / f"{s}_matched.json", out)
    print("matched", s, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
