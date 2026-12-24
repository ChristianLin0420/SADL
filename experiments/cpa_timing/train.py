"""Matched training tree with exact shared prefixes and crash-safe restarts."""

from .probes import prepare, measure
from .core import *
import gzip, shutil

MILESTONES = [256 + 512 * i for i in range(9)] + [5017]


def pulse(r, bank, start):
    r.restore(start)
    path = D / f"pulse_{r.seed}_{r.i}.json"
    if path.exists():
        return
    i = r.i
    out = {}
    for k in ("H", "C"):
        r.restore(start)
        r.branch(k)
        rows = [measure(r, bank, True)]
        r.run(i + 16)
        rows.append(measure(r, bank, True))
        r.branch("H")
        for n in [32, 80]:
            r.run(i + n)
            rows.append(measure(r, bank, True))
        out[k] = rows
    assert out["H"][0]["Z"] == out["C"][0]["Z"]
    atomic_json(path, out)


def verify(s, k):
    tag = f"{s}_{k}"
    f = D / (tag + ".json")
    if not f.exists():
        return False
    data = read(f)
    assert data["weights"] == sha(R / (tag + ".pt"))
    assert data["logs"] == sha(R / (tag + ".json.gz"))
    assert [x["step"] for x in data["curve"]] == MILESTONES
    return True


def finish(r, k):
    assert r.i == 5017 and len(r.logs) == 5017
    tag = f"{r.seed}_{k}"
    p = R / (tag + ".pt")
    atomic_torch(p, {a: v.detach().cpu() for a, v in r.model.state_dict().items()})
    log = R / (tag + ".json.gz")
    with gzip.open(log, "wt") as fp:
        json.dump(r.logs, fp, allow_nan=False)
    summaries = []
    for i in range(0, len(r.logs), 64):
        part = r.logs[i : i + 64]
        summaries.append(
            dict(
                step=part[-1]["step"],
                **{
                    a: float(np.mean([x[a] for x in part if a in x]))
                    for a in part[0]
                    if a != "step"
                },
            )
        )
    atomic_json(
        D / (tag + ".json"),
        dict(
            weights=sha(p),
            logs=sha(log),
            curve=r.curve,
            loss=summaries,
            peak=torch.cuda.max_memory_allocated(),
        ),
    )
    assert verify(r.seed, k)
    print("final", tag, flush=True)


def train(s, b, bank):
    if all(verify(s, k) for k in PAIR):
        return
    assert shutil.disk_usage(R).free > 3 * 2**30
    r = Runner(b, s)
    warm = R / f"warm{s}.pt"
    if not warm.exists():
        r.run(256)
        r.calibrate()
        r.curve.append(measure(r, bank))
        r.save(warm)
    pulse(r, bank, warm)
    for first in "HCBSX":
        keys = [k for k, v in PAIR.items() if v[0] == first and not verify(s, k)]
        if not keys:
            continue
        trunk = R / f"trunk{s}_{first}.pt"

        def advance(path, end):
            def hook(r):
                if r.i in MILESTONES:
                    r.curve.append(measure(r, bank))
                    r.save(path)
                elif r.i % 256 == 0:
                    r.save(path)

            r.run(end, hook)

        if trunk.exists():
            r.restore(trunk)
        else:
            r.restore(warm)
            r.branch(first)
        assert r.k == first and r.i <= 2304
        advance(trunk, 2304)
        if first == "H":
            pulse(r, bank, trunk)
        for k in keys:
            scratch = R / f"branch{s}_{k}.pt"
            if scratch.exists():
                r.restore(scratch)
            else:
                r.restore(trunk)
                r.branch(PAIR[k][1])
            if r.i < 4352:
                assert r.k == PAIR[k][1]
                advance(scratch, 4352)
            r.branch("B")
            advance(scratch, 5017)
            finish(r, k)
            scratch.unlink(missing_ok=True)
        trunk.unlink(missing_ok=True)
    assert all(verify(s, k) for k in PAIR)
    warm.unlink(missing_ok=True)


def main():
    pilot = read(D / "pilot.json")
    assert len(pilot) == 4 and all(x["resume"] for x in pilot)
    assert max(x["change"] for x in pilot) > 1e-8
    assert len(read(D / "bank.json")["episodes"]) == 512
    assert read(D / "theory.json")["gradient_max"] < 1e-12
    assert read(D / "power.json")["design"] == "estimation only"
    b = init("train")
    bank = prepare(b)
    for s in SEEDS:
        if s >= 7406 and (D / "second_gpu.json").exists():
            while not (D / f"device_{s}.json").exists():
                time.sleep(30)
            assert all(verify(s, k) for k in PAIR)
        else:
            train(s, b, bank)
    print("all visual endpoints validated", flush=True)


if __name__ == "__main__":
    main()
