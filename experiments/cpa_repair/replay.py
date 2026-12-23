"""Reproduce the primary runs with parameter gradient diagnostics."""

from .localize import *


def run(j, n):
    mark(f"replay{j}")
    d = blockdata()
    cr = crossdata(d)
    for q in range(j, 6, n):
        seed = q % 3
        key = ["paired", "unpaired"][q // 3]
        folds = prepare(seed, d, cr)
        trace = []
        m = fit(folds, key, 3072 + seed, trace, legacy=True)
        v, c, net = folds[-1]
        out = dict(trace=torch.stack(trace))
        with torch.no_grad():
            score0, _ = apply(m, key, v, net)
            original = torch.tensor(
                np.load(T / f"out/result{seed}_{key}.npz")["s"], device="cuda"
            )
            out["delta"] = (score0 - original).abs().max()
            assert out["delta"] < 1e-5 and torch.equal(
                score0.argmax(1), original.argmax(1)
            )
            if q < 3:
                for arm in extra:
                    m.load_state_dict(
                        torch.load(T / f"out/ablate{seed}_{arm}.pt", weights_only=True)
                    )
                    a = m(v, v["pred"])[:, :, :192]
                    other = m(c, c["pred"])[:, :, :192]
                    out[arm + "_fixed"] = score(
                        net, c, c["pred"] + other - avg(a)[256:]
                    )
                    out[arm + "_duplicate"] = score(
                        net, v, v["pred"] + a - avg(torch.cat([a, a[:, 1:3]], 1))
                    )
            save(T / f"out/replay{q}.npz", **out)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
