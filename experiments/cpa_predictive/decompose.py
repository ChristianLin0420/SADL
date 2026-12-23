"""Exact held-out representation-risk decomposition, without modifying the fitted code."""

from .exchange import *


def main(s):
    setup(f"decompose{s}")
    result = []
    for k in ["101", "100", "A", "H"]:
        g, h = [t(np.load(R / f"pc{s}_{k}_{tag}.npy")) for tag in ["fit", "fresh"]]
        ys, co = target("fit", g, "main")
        ts, _ = target("fresh", h, "main", co)
        cfg = json.loads((O / f"{s}_{k}_main.json").read_text())
        p = np.load(O / f"proposal_{s}_{k}.npz")
        j = int(p["donor"])
        keep = [i for i in range(192) if i != j]

        def retained(a):
            return torch.cat([torch.ones_like(a[:, :1]), a[:, keep]], 1)

        A, B = retained(g), retained(h)
        pinv = torch.linalg.solve(A.T @ A, A.T)
        M = t(np.stack([np.zeros(g.shape[1]), p["delta"][0], p["delta"][1]])).T
        v = g[:, j, None] + g @ M
        v2 = h[:, j, None] + h @ M
        train = v - A @ (pinv @ v)
        test = v2 - B @ (pinv @ v)
        tr = train.square().mean(0)
        te = test.square().mean(0)
        ref = np.load(O / f"risk_{s}_{k}_main.npz")["risk"][:, :3].mean(2)
        for i, (y, z, norm) in enumerate(zip(ys, ts, cfg["norm"])):
            Y = y.mean(1)
            base = B @ (pinv @ Y)
            residual = z - base[:, None, :]
            beta = train.T @ Y / len(g) / tr[:, None]
            c = torch.einsum("na,nbd->abd", test, residual) / len(h)
            align = 2 * (c.mean(1) * beta).sum(1) / norm
            scale = te * beta.square().sum(1) / norm
            gain = align - scale
            oracle = (c[:, 0] * c[:, 1]).sum(1) / te / norm
            uncond = (residual[:, 0] * residual[:, 1]).sum(1).mean() / norm
            np.testing.assert_allclose(cpu(uncond - gain), ref[i], atol=1e-7, rtol=0)
            for a, method in enumerate(["original", "joint", "shuffle"]):
                result.append(
                    dict(
                        seed=s,
                        k=k,
                        target=["state", "interaction"][i],
                        method=method,
                        training_variance=tr[a].item(),
                        test_variance=te[a].item(),
                        variance_ratio=(te[a] / tr[a]).item(),
                        alignment=align[a].item(),
                        cost=scale[a].item(),
                        gain=gain[a].item(),
                        conditional_optimum=oracle[a].item(),
                        transfer_loss=(oracle[a] - gain[a]).item(),
                        baseline=uncond.item(),
                    )
                )
    write(O / f"decompose_{s}.json", result)
    print("verified", len(result))


if __name__ == "__main__":
    main(int(sys.argv[1]))
