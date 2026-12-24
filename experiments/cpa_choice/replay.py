"""Audit first hits. For observed paired conflicts, remove the queue difference."""

from .branch import *


def load(i):
    p = B / f"root{i}.npz"
    while not p.exists():
        time.sleep(2)
    return np.load(p)


def conflict(hit):
    a = hit > 0
    return a.any(1).all() and not a.all(0).any()


@torch.no_grad()
def main(j):
    receive(f"choice_replay{j}")
    m = model(9821).eval()
    s = 9501 + j
    setup(m, s)
    solver = Solver(m, 4)
    e = env()
    for i in (k for l in range(256) for k in (l, 256 + l) if k % 3 == j):
        a = load(i)
        x, g, idx, u, r, hit = [
            a[k] for k in ("x", "g", "idx", "commands", "repl", "hits")
        ]
        assert int(a["s"]) == s
        # Every arm on a conflict, all host actions plus an unrelated command elsewhere.
        c = i >= 256 and conflict(hit)
        num = 0
        for p, row in enumerate(x):
            for k in (range(16) if c else {int(idx[p]), (int(idx[p]) + 7) % 16}):
                begin(e, row, g, i >= 256)
                h, y, _ = execute(e, np.vstack((u[p, k], r[p * 16 + k])))
                assert h == hit[p, k]
                np.testing.assert_array_equal(y[:5], a["states"][p * 16 + k])
                np.testing.assert_array_equal(y[5:], a["end"][p * 16 + k])
                num += 1
        if c:
            # Which queue to retain is independent of the rewards.
            b = (i // 2) % 2
            t = 1 - b
            common = hit.copy()
            worlds = []
            images = []
            h = []
            for cmd in u[b]:
                w = env()
                begin(w, x[t], g, True)
                h.append(execute(w, cmd)[0])
                worlds.append(w)
                images.append(w.render().copy())
            z = encode(m, np.stack(images))
            draw = noise(982000 + i)
            q = torch.cat(
                [
                    solver.solve(sub, torch.tensor(a["goal"], device="cuda"), draw)[0]
                    for sub in z.split(4)
                ]
            )
            sc = StandardScaler()
            sc.mean_ = a["mean"]
            sc.scale_ = a["std"]
            repl = physical(q.cpu().numpy(), sc)
            for k, w in enumerate(worlds):
                h2 = execute(w, repl[k])[0]
                w.close()
                common[t, k] = h[k] or (25 + h2 if h2 else 0)
            np.savez(B / f"common{i}.npz", hits=common, queue=b, repl=repl)
        print("checked", i, num, int(c))


if __name__ == "__main__":
    main(int(sys.argv[1]))
