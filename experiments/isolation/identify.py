from pathlib import Path
from mh_peira_svreg.isolation import subspace, estimate, decompose, overlap
from mh_peira_svreg.shared_target import Targets
from experiments.use.env import sample
import numpy as np, pandas as pd, sys

ROOT = Path("docs/mh_peira/conditional")
OLD = ROOT / "rank/evidence"
E = ROOT / "isolation/evidence"
E.mkdir(parents=True, exist_ok=True)
SEEDS = range(11200, 11216)


def simulate(seed, case, r, offset, n):
    d = sample(
        seed,
        case if case in ("background", "slow") else "scarce",
        0 if case == "none" else 100 if case == "always" else r,
        offset,
        n,
    )
    a = d["actions"]
    M = d["mixing"]
    if case == "gain":
        # Independent gain switch on arm driven by a pre-action nuisance. Object switch unchanged.
        x = d["states"][:, :-1, 6:7]
        delta = np.zeros((n, 129, 2))
        for j in range(128):
            delta[:, j + 1] = 0.92 * delta[:, j] + 0.4 * (x[:, j] > 1) * a[:, j]
        d["observations"] += delta @ M[:, :2].T
    if case == "sensor":
        d["observations"][:, 1:] += 0.3 * a @ M[:, 4:6].T
    return d


def run(cases):
    for case in cases:
        tab = np.load(OLD / "scarce_11200.npz")
        rows = []
        saved = []
        for i, s in enumerate(SEEDS):
            radius = tab["radius"][i]
            gen = lambda offset, n: simulate(s, case, radius, offset, n)
            base = gen(140, 64)
            V = subspace(base["observations"], base["actions"])
            M = base["mixing"]
            old = Targets(base, s)
            rec = {}
            for n in ([256, 1024] if case == "scarce" else [256]):
                folds = [gen(j, n) for j in (141, 142)]
                res = {}
                for name, basis in [("quiet", V), ("raw", np.eye(32))]:
                    # Full raw spectrum with shifted controls
                    mats = [
                        estimate(d["observations"], d["actions"], basis) for d in folds
                    ]
                    res[name] = [decompose(basis, g) for g in mats]
                    if name == "quiet":
                        rec["G" + str(n)] = np.stack(mats)
                data = [old.estimate(d) for d in folds]
                for key in ("full", "single", "shifted"):
                    res[key] = [(d[key], d["lam"], d["cutoff"]) for d in data]
                res["random"] = [
                    (
                        np.linalg.qr(
                            np.random.default_rng(s + j * 123).normal(size=(32, 2))
                        )[0],
                        0,
                        0,
                    )
                    for j in (1, 2)
                ]
                for name, ((u, l, t), (v, b, c)) in res.items():
                    ov = overlap(u, v)
                    active = (
                        bool(ov > 0.5 and l > t and b > c)
                        if name in ("quiet", "raw")
                        else (all(z["ok"] for z in data) if name == "full" else False)
                    )
                    arm, obj = overlap(u, M[:, :2]), overlap(u, M[:, 2:4])
                    rec[name + str(n)] = u
                    rec[name + "on" + str(n)] = active
                    rows.append(
                        dict(
                            seed=s,
                            case=case,
                            n=n,
                            method=name,
                            active=int(active),
                            lam=l,
                            cut=t,
                            lam2=b,
                            cut2=c,
                            rep=ov,
                            arm=arm,
                            obj=obj,
                            ratio=arm / max(obj, 1e-12),
                            bg=overlap(u, M[:, 4:]) / 2,
                            angle=np.degrees(
                                np.arccos(
                                    np.clip(
                                        np.linalg.svd(
                                            u.T @ M[:, 2:4], compute_uv=False
                                        ).min(),
                                        0,
                                        1,
                                    )
                                )
                            ),
                            discard=1 - overlap(V, M[:, 2:4]),
                            rate=folds[0]["contacts"].mean(),
                        )
                    )
            saved.append(rec)
            print(case, s, flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(E / (case + ".csv"), index=False)
        np.savez_compressed(
            E / (case + ".npz"),
            **{k: np.stack([d[k] for d in saved]) for k in saved[0]}
        )
        print(
            df.groupby(["n", "method"])[
                ["active", "rep", "arm", "obj", "ratio", "angle"]
            ]
            .mean()
            .to_string(),
            flush=True,
        )


if __name__ == "__main__":
    run(
        sys.argv[1:]
        or ["scarce", "none", "always", "background", "slow", "gain", "sensor"]
    )
