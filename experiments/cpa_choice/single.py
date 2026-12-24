"""One-environment CEM sensitivity for all held-out natural choices."""

from .replay import *


@torch.no_grad()
def main(j):
    receive(f"choice_single{j}")
    m = model(9821).eval()
    setup(m, 9501 + j % 3)
    solver = Solver(m, 1)
    e = env()
    rows = []
    for i in range(j, 256, 6):
        if i // 6 % 4 != 3:
            continue
        a = load(i)
        x = a["x"][0]
        g = a["g"]
        draw = noise(982000 + i)
        sc = StandardScaler()
        sc.mean_ = a["mean"]
        sc.scale_ = a["std"]
        goal = torch.tensor(a["goal"], device="cuda")
        for k, cmd in enumerate(a["commands"][0]):
            begin(e, x, g, False)
            h, _, _ = execute(e, cmd)
            if not h:
                z = encode(m, e.render()[None].copy())
                u = solver.solve(z, goal, draw)[0].cpu().numpy()
                h2, _, _ = execute(e, physical(u, sc)[0])
                if h2:
                    h = h2 + 25
            rows.append([i, k, h, a["hits"][0, k]])
        print(i)
    np.savetxt(
        B / f"single{j}.csv",
        rows,
        delimiter=",",
        fmt="%d",
        header="root,choice,batch1,batch4",
        comments="",
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
