"""Pilot-only full parameter and solve checks before starting the training tree."""

from .probes import *


def main():
    b = init("check")
    bank = prepare(b)
    checks = []
    for s in (7310, 7311):
        r = Runner(b, s)
        path = R / f"{s}_warm.pt"
        r.restore(path)
        r.branch("C")
        row = measure(r, bank)
        start = r.update(monitor=True)
        r.restore(path)
        r.branch("C")
        replay = r.update(monitor=True)
        assert replay == start and np.isfinite(start["condition"])
        assert start["pred"] == next(
            x["first"]["pred"]
            for x in read(D / "pilot.json")
            if x["seed"] == s and x["k"] == "H"
        )
        print(s, start, flush=True)
        checks.append(dict(seed=s, metric=start, probe=row))
        del r
    assert max(x["metric"]["clip_delta"] for x in checks) > 1e-8
    atomic_json(D / "check.json", checks)


if __name__ == "__main__":
    main()
