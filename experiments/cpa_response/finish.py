"""Measure coupled first-hit labels. One active CEM solve per unsolved branch."""

from .data import *


def read(name):
    p = D / name
    while not p.exists():
        time.sleep(1)
    return np.load(p)


@torch.no_grad()
def run(j, n):
    receive(f"response_end{j}")
    m = model(10111).eval()
    setup(m, 9501 + j % 3)
    solver = Solver(m, 4)
    w = env()
    t = time.time()
    ids = list(range(j, 1024, n))
    ids.sort(key=lambda i: (i < 448, i))
    for l, i in enumerate(ids):
        path = D / f"f{i}.npz"
        if path.exists():
            continue
        a = read(f"n{i}.npz")
        h = a["hit"].copy()
        sc = StandardScaler()
        sc.mean_ = a["mean"]
        sc.scale_ = a["std"]
        miss = np.where(h == 0)[0]
        repl = np.zeros_like(a["cmd"])
        if len(miss):
            z = encode(m, a["images"][miss, -1])
            g = encode(m, a["aim"][None])
            draw = noise(1015000 + i)
            u = torch.cat(
                [
                    solver.solve(
                        (
                            part
                            if len(part) == 4
                            else torch.cat([part, part[:1].expand(4 - len(part), -1)])
                        ),
                        g,
                        draw,
                    )[0]
                    for part in z.split(4)
                ]
            )[: len(miss)]
            repl[miss] = physical(u.cpu().numpy(), sc)
            for k in miss:
                begin(w, a["x"], a["g"], False)
                first, y, _ = execute(w, a["cmd"][k])
                assert not first
                np.testing.assert_array_equal(y[-1], a["state"][k, -1])
                second, _, _ = execute(w, repl[k])
                h[k] = 25 + second if second else 0
        save(path, hit=h, repl=repl)
        if l % 4 == 0:
            print(i, l, len(miss), round(time.time() - t, 2))


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
