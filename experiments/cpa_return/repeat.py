"""Repeat a deterministic subset with independent resets, record outcome agreement and throughput."""

from .fit import *


@torch.no_grad()
def run(g):
    device(f"repeat{g}")
    m = load()
    e = env()
    es = [env() for _ in range(32)]
    audit = T / f"repeat{g}"
    audit.mkdir(exist_ok=True)
    start = time.time()
    for i in range(99000 + g, 99256, 8):
        # Same action and continuation, independent environment instances.
        f = np.load(T / "roots" / f"{i}.npz")
        for j, b in enumerate(es):
            reset(b, f["x"][j // 16], f["g"])
        u = np.tile(f["a"], (2, 1, 1))
        hit1, st = zip(*(play(b, v) for b, v in zip(es, u)))
        t = code(m, np.stack([b.render() for b in es]))
        a2 = plan(
            m, t, torch.tensor(f["z"][2:], device="cuda").expand(32, -1), u[:, -5:]
        )
        hit2, end = zip(*(play(b, v) for b, v in zip(es, a2)))
        np.savez(
            audit / f"{i}.npz",
            hit=np.stack([hit1, hit2], 1).reshape(2, 16, 2),
            end=end,
            a2=a2,
        )
    print("seconds", time.time() - start)
    print(
        "params",
        sum(v.numel() for v in Net("cpa").parameters()),
        sum(v.numel() for v in m.parameters()),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
