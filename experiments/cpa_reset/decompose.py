"""Identify which measured moments supply the auxiliary gradient at the code."""

from .aux import *
import csv


def run(j, n):
    receive("source" + str(j))
    torch.cuda.set_per_process_memory_fraction(0.12)
    d = Data()
    aux = Auxiliary(d)
    m = model(9595).eval()
    rng = np.random.default_rng(9595)
    samples = [rng.choice(d.index, 256, False) for _ in range(4)]
    names = [
        f"{s}_{a}_normal"
        for s in (9501, 9502, 9503)
        for a in ("host", "J", "S", "forward")
    ]
    rows = []
    for name in names[j::n]:
        m.load_state_dict(
            torch.load(
                T / "models" / name / "m100.pt", weights_only=True, map_location="cpu"
            )
        )
        for k, ix in enumerate(samples):
            x, a, idx = get(batch(d, ix))
            f, q, ep = aux.inputs(x, a, idx)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                code = torch.cat([m.encode(dict(pixels=t))["emb"] for t in x.split(32)])
            z = code.detach().float().requires_grad_(True)
            w = whiten(z) / np.sqrt(192)
            ps, ac, sh = [
                scores(w, f, b, ep)
                for b in (q[:, :, :1], q[:, :, 1:], q.roll(11, 0)[:, :, 1:])
            ]

            def grad(v):
                return torch.autograd.grad(v, z, retain_graph=True)[0].flatten()

            for arm in ["S", "J", "forward"]:
                u = grad(ps[arm])
                v = grad(ac[arm])
                b = grad(sh[arm])
                rows.append(
                    [
                        name,
                        k,
                        arm,
                        *[float(r[arm].detach()) for r in [ps, ac, sh]],
                        float(v.norm() / u.norm()),
                        float(b.norm() / u.norm()),
                        float(torch.nn.functional.cosine_similarity(u + v, u, dim=0)),
                        float((u * v).sum() / u.square().sum()),
                    ]
                )
        print(name, len(rows))
    with open(T / f"components{j}.csv", "w") as fp:
        wr = csv.writer(fp)
        wr.writerow(
            "fit batch score passive action shuffled action_ratio shuffle_ratio passive_cosine inner_over_passive_sq".split()
        )
        wr.writerows(rows)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
