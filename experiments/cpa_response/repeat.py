"""Post hoc sensitivity. Freeze all first plans and vary only second-solve randomness."""

from .finish import *
import pandas as pd


@torch.no_grad()
def run(j):
    receive(f"response_repeat{j}")
    m = model(993).eval()
    setup(m, 9501 + j % 3)
    solver = Solver(m, 1)
    w = env()
    choices = {
        k: read(f"score{k}.npz")["cost"].argmin(1)
        for k in ("host", "B", "C", "D", "E", "G")
    }
    rows = []
    for i in range(j, 256, 6):
        a = read(f"n{i}.npz")
        sc = StandardScaler()
        sc.mean_ = a["mean"]
        sc.scale_ = a["std"]
        g = encode(m, a["aim"][None])
        methods = {"A": int(a["idx"]), **{k: int(v[i]) for k, v in choices.items()}}
        for k in sorted(set(methods.values())):
            initial = int(a["hit"][k])
            values = []
            if not initial:
                z = encode(m, a["images"][k, -1][None])
            for t in range(4):
                hit = initial
                if not hit:
                    draw = noise(1015000 + i + 10000 * t)
                    q = solver.solve(z, g, draw)[0].cpu().numpy()
                    begin(w, a["x"], a["g"], False)
                    assert execute(w, a["cmd"][k])[0] == 0
                    second = execute(w, physical(q, sc)[0])[0]
                    if second:
                        hit = 25 + second
                for name, v in methods.items():
                    if v == k:
                        rows.append([i, 9501 + j % 3, name, k, t, initial, hit])
        print(i)
    pd.DataFrame(
        rows, columns="root fit method action draw initial hit".split()
    ).to_csv(D / f"repeat{j}.csv", index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]))
