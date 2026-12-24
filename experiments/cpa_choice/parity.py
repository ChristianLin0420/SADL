"""Independently recompute natural reference actions with batch one and compare to cached prefixes."""

from .replay import *


@torch.no_grad()
def run(j):
    receive(f"choice_parity{j}")
    m = model(98).eval()
    s = 9501 + j
    setup(m, s)
    solver = Solver(m, 1)
    e = env()
    rows = []
    for i in range(j, 256, 3):
        a = load(i)
        k = int(a["idx"][0])
        x = a["x"][0]
        g = a["g"]
        begin(e, x, g, False)
        h, _, _ = execute(e, a["plan"][0])
        z = encode(m, e.render()[None].copy())
        u = (
            solver.solve(z, torch.tensor(a["goal"], device="cuda"), noise(982000 + i))[
                0
            ]
            .cpu()
            .numpy()
        )
        sc = StandardScaler()
        sc.mean_ = a["mean"]
        sc.scale_ = a["std"]
        cmd = physical(u, sc)[0]
        h2, _, _ = execute(e, cmd)
        hit = h or (25 + h2 if h2 else 0)
        rows.append([i, hit, int(a["hits"][0, k]), np.max(abs(cmd - a["repl"][k]))])
        print(*rows[-1])
    np.savetxt(
        B / f"parity{j}.csv",
        rows,
        delimiter=",",
        header="root,batch1,batch4,maxdiff",
        comments="",
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
