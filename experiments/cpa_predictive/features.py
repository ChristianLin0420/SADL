"""Frozen data-dependent whitening. The first 384 fit pairs only set geometry."""

from .cache import *


def decorrelate(X):
    X = X - X.mean(0)
    cov = X.T @ X / len(X)
    e, V = torch.linalg.eigh(cov)
    return V.flip(1), e.flip(0)


def run(s):
    setup(f"geometry{s}")
    for k in ["101", "100", "A", "H"]:
        T = time.time()
        data = np.load(R / f"{s}_{k}_fit.npz")
        n = 768
        z = torch.as_tensor(data["z"][:n], device="cuda", dtype=torch.double)
        f = torch.as_tensor(data["v"][:n], device="cuda", dtype=torch.double)
        rng = np.random.default_rng(80321)
        W = torch.tensor(
            rng.normal(size=(2048, 64)) / np.sqrt(2048),
            device="cuda",
            dtype=torch.double,
        )
        V, e = decorrelate(z)
        assert e[-1] > e[0] * 1e-11
        U = V / e.sqrt()
        a = (z - z.mean(0)) @ U
        y = (f - f.mean(0)) @ W
        coef = a.T @ y / n
        resid = y - a @ coef
        v, r = decorrelate(resid)
        B = v[:, r > r[0] * 1e-7] / r[r > r[0] * 1e-7].sqrt()
        G = torch.cat([a, resid @ B], 1)
        err = (G.T @ G / n - torch.eye(G.shape[1], device="cuda")).abs().max().item()
        assert err < 1e-6
        to = lambda t: t.cpu().numpy()
        np.savez(
            O / f"{s}_{k}_map.npz",
            z=to(z.mean(0)),
            v=to(f.mean(0)),
            U=to(U),
            e=to(e),
            W=to(W @ B),
            C=to(coef @ B),
            err=err,
        )
        print(s, k, err, time.time() - T, flush=True)
        for tag in [
            "fit",
            "dev",
            "fresh",
            "paired",
            "conflict",
            "natural",
            "decision",
            "sweeps",
            "train",
            "design",
        ]:
            d = np.load(R / f"{s}_{k}_{tag}.npz")
            zz = torch.tensor(d["z"], device="cuda", dtype=torch.double)
            ff = torch.tensor(d["v"], device="cuda", dtype=torch.double)
            code = (zz - z.mean(0)) @ U
            basis = ((ff - f.mean(0)) @ W - code @ coef) @ B
            np.save(
                R / f"pc{s}_{k}_{tag}.npy", to(torch.cat([code, basis], 1)).astype("f")
            )


if __name__ == "__main__":
    run(int(sys.argv[1]))
