"""Independent batch-one confirmation for fixed decisions, covering every selective threshold."""

from .finish import *


@torch.no_grad()
def main(j):
    receive(f"response_audit{j}")
    m = model(987).eval()
    setup(m, 9501 + j % 3)
    solver = Solver(m, 1)
    w = env()
    rows = []
    scores = {
        name: read(f"score{name}.npz") for name in ("host", "B", "C", "D", "E", "G")
    }
    for i in range(j, 256, 6):
        a = read(f"n{i}.npz")
        idx = int(a["idx"])
        sc = StandardScaler()
        sc.mean_ = a["mean"]
        sc.scale_ = a["std"]
        draw = noise(1015000 + i)
        z, g = encode(m, np.stack([a["init"], a["aim"]]))
        old = solver.solve(z, g, noise(1012000 + i))[0].cpu().numpy()
        np.testing.assert_array_equal(physical(old, sc)[0], a["cmd"][idx])
        choices = {idx}
        for name, f in scores.items():
            q = f["prob"][:, i]
            gap = q - q[:, idx, None]
            choices.add(int((gap.mean(0) - gap.std(0, ddof=1)).argmax()))
            if name in ("host", "E"):
                choices.add(int(q.mean(0).argmax()))
                choices.add(int(f["cost"][i].argmin()))
        g = encode(m, a["aim"][None])
        for k in sorted(choices):
            begin(w, a["x"], a["g"], False)
            h, state, _ = execute(w, a["cmd"][k])
            assert h == a["hit"][k]
            np.testing.assert_array_equal(state[-1], a["state"][k, -1])
            if not h:
                z = encode(m, w.render()[None].copy())
                q = solver.solve(z, g, draw)[0].cpu().numpy()
                h2, _, _ = execute(w, physical(q, sc)[0])
                if h2:
                    h = 25 + h2
            rows.append([i, k, h])
        print(i, len(rows))
    np.savetxt(
        D / f"single{j}.csv",
        rows,
        delimiter=",",
        header="root,choice,hit",
        comments="",
        fmt="%d",
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
