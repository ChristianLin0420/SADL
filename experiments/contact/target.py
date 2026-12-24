from .replay import E, folder, SEEDS
from experiments.isolation.identify import E as ISO, OLD, simulate
from experiments.selective.screen import interval
from mh_peira_svreg.contact_response import Teacher, product, predict, quad, ridge
from mh_peira_svreg.isolation import subspace, estimate, decompose, overlap
from experiments.linear_dynamics.env import generate, DynamicsConfig, observation_mixing
from sklearn.metrics import average_precision_score
import numpy as np, pandas as pd, json


def setup(i, case="scarce"):
    s = 11200 + i
    r = np.load(OLD / "scarce_11200.npz")["radius"][i]

    def gen(o, n):
        if case == "matched":
            return generate(
                s + o * 1000000,
                n,
                129,
                radius=r,
                config=DynamicsConfig(burnin=256, noise_phi=0.92, noise_scale=0.05),
                mixing=observation_mixing(s),
            )
        return simulate(s, case, r, o, n)

    if case == "matched":
        d = gen(140, 64)
        v = subspace(d["observations"], d["actions"])
        d = gen(141, 256)
        U = decompose(v, estimate(d["observations"], d["actions"], v))[0]
    else:
        U = np.load(ISO / (case + ".npz"))["quiet256"][i]
    n = 256 if case == "scarce" else 64
    return gen, Teacher(gen(184, n), U), n, r


def critic(f, v, P, kind):
    x, a, y, t = f
    h, b, u, q = v
    if kind == "constant":
        return np.broadcast_to(t.mean(0), q.shape)
    if kind == "shift":
        t = product(y, np.roll(a, 128, 0))
    if kind == "displacement":
        # Executed displacement regression with command included, differentiated
        # analytically by central differences for the quadratic map.
        def forecast(c):
            return predict(np.c_[x @ P, a], y, np.c_[h @ P, c])

        return np.stack(
            [(forecast(e + b * 0) - forecast(-e + b * 0)) / 2 for e in np.eye(2)], 2
        ).reshape(-1, 4)
    if kind == "interaction":
        # Residual regressed directly on action x context, no moment label.
        m, s = (x @ P).mean(0), (x @ P).std(0)
        A = quad((x @ P - m) / s)
        d = ridge((a[:, :, None] * A[:, None]).reshape(len(x), -1), y)
        return np.stack([quad((h @ P - m) / s) @ j for j in np.split(d, 2)], 2).reshape(
            -1, 4
        )
    return predict(x @ P, t, h @ P)


def run():
    rows = []
    for case in ("scarce", "none", "always", "gain", "slow", "matched"):
        for i, s in enumerate(SEEDS):
            gen, t, n, r = setup(i, case)
            a, b, d = [gen(o, n) for o in [185, 186, 188]]
            fits = [t.data(a), t.data(b)]
            audit = t.data(d)
            c = d["contacts"].ravel()
            W = np.load(folder / "C10.npz")["encoder"][i].T
            plans = dict(full=t.P, latent=W, constant=t.P, shift=t.P)
            if case == "scarce":
                plans.update(
                    displacement=t.P,
                    interaction=t.P,
                    pc3=t.P[:, -3:],
                    H10=np.load(folder / "H10.npz")["encoder"][i].T,
                    raw=np.eye(32),
                )
            for kind, P in plans.items():
                cv = []
                risks = []
                ap = []
                for j in range(2):
                    v = critic(fits[j], audit, P, kind)
                    risks.append(np.square(v - audit[-1]).sum(1).mean())
                    if 0 < c.mean() < 1:
                        ap.append(average_precision_score(c, np.linalg.norm(v, axis=1)))
                    if kind in ("full", "latent"):
                        p = critic(fits[j], fits[1 - j], P, kind)
                        cv.append(np.square(p - fits[1 - j][-1]).sum(1).mean())
                rows.append(
                    dict(
                        seed=s,
                        case=case,
                        model=kind,
                        cv=np.mean(cv) if cv else None,
                        risk=np.mean(risks),
                        ap=np.mean(ap) if ap else None,
                        rate=c.mean(),
                        obj=overlap(t.U, d["mixing"][:, 2:4]),
                        arm=overlap(t.U, d["mixing"][:, :2]),
                    )
                )
        df = pd.DataFrame(rows)
        df.to_csv(E / "risk.csv", index=False)
        g = df[df.case == case].pivot(index="seed", columns="model", values="risk")
        print(
            case, interval(g.constant - g.full), interval(g.latent - g.full), flush=True
        )
        if case == "scarce":
            v = [interval(g[k] - g.full) for k in ("constant", "latent")]
            (E / "target.json").write_text(
                json.dumps(
                    dict(signal=v[0], missed=v[1], passed=all(j["low"] > 0 for j in v)),
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    run()
