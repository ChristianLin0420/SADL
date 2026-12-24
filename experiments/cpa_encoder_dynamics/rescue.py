"""Locked comparison for the eligible development checkpoint."""

from .branches import *


def checkpoint(s, k):
    return D / (f"{s}_A.pt" if k == "A" else f"cache/{s}_{k}.pt")


def load(s, k):
    m = core.pilot_model(core.pilot_cell(s, 64), 10)[0].cuda()
    m.load_state_dict(
        torch.load(checkpoint(s, k), map_location="cpu", weights_only=False)["model"]
    )
    return m.eval().requires_grad_(False)


def run(s, arm):
    setup(f"{s}_{arm}")
    r = Branch(s)
    k = "100" if arm == "weak" else "101"
    r.restore(checkpoint(s, k))
    assert r.i == 1024
    if arm not in ("weak", "base"):
        from .correction import Correct

        rng = core.rng_state()
        extra = Correct(s, r.model, arm)
        core.restore_rng(rng)
    for stage in ("on", "off"):
        name = arm + "_" + stage
        dest = O / f"{s}_{name}.json"
        if dest.exists():
            r.restore(checkpoint(s, name))
            continue
        log = []
        t = time.time()
        for j in range(256):
            r.step("H")
            if stage == "on" and arm not in ("weak", "base"):
                log.append(extra.step(r.model, j))
            if (j + 1) % 32 == 0:
                print(name, r.i, time.time() - t, log[-1:] or r.logs[-1:], flush=True)
                r.save(checkpoint(s, name))
        write(
            dest,
            dict(
                seed=s,
                arm=arm,
                stage=stage,
                elapsed=time.time() - t,
                peak=torch.cuda.max_memory_allocated(),
                sha=digest(checkpoint(s, name)),
                logs=r.logs[-256:],
                extra=log,
            ),
        )


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
