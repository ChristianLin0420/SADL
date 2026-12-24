"""Small-batch restoration and conditional gradient test. No pilot settings chosen."""

from .pilot import setup, rollback, path, sys, np, atomic_json, T, torch


def main(s):
    r = setup(s, "smoke")
    take = r.batch
    r.batch = lambda i: take(i)[:16]
    f = path(s, "prefix")
    ok = rollback(r, f)
    print(ok)
    assert r.logs[-1]["step"] == r.i
    r.supervise = True
    r.weights["D"] = np.diag([0.1, 0.1, 0, 0])
    r.branch("D")
    row = r.update(monitor=True)
    assert row["clip_delta"] > 0 and row["weak"] > 0
    atomic_json(
        T / f"{s}_smoke.json",
        dict(batch=16, rollback=ok, update=row, peak=torch.cuda.max_memory_allocated()),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
