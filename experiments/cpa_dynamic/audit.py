"""Read-only feasibility checks without using validation outcomes."""

from .common import *
from .certificate import design, history
from .witness import witness
from mh_peira_svreg.dynamic import Stratum, audit, certified
import json


def support(z, u):
    fit, check, sup = design(z, u)
    families = {
        "fit": fit,
        "check": check,
        "joint": fit + check,
        "global": fit[:1],
        "global_pair": fit[:1] + check[:1],
    }
    result = {k: witness(g) for k, g in families.items()}
    return result, fit, check


def sensitivity(groups, u, lows, methods):
    # Reexpress fixed raw cross moments under actual minibatch whiteners.
    h = history(u[:512]).reshape(-1, 4)
    low = np.linalg.cholesky(h.T @ h / len(h))
    result = {k: [] for k in methods}
    for b in lows:
        mat = np.linalg.solve(b, low).T
        rotated = [
            Stratum(*[x @ mat for x in [g.fj, g.fl, g.vj, g.vl]]) for g in groups
        ]
        for k, m in methods.items():
            x = audit(rotated, np.array(m["M"]))
            result[k].append([x["margin"], x["leak"], int(certified(x))])
    return result


def run(s):
    for f in sorted(R.glob(f"{s}_traj*.npz")):
        step = f.stem.split("traj")[-1]
        out = T / f"{s}_proof{step}.json"
        if out.exists():
            continue
        proof, _, _ = support(**dict(np.load(f)))
        atomic_json(out, proof)
        print(
            s,
            step,
            [f"{k} {v['relaxed_upper']:.3g}" for k, v in proof.items()],
            flush=True,
        )
    if not (T / f"{s}_pilot.json").exists():
        return
    pilot = read(T / f"{s}_pilot.json")
    lows = np.load(T / f"{s}_whitening.npy")
    for j, b in enumerate(pilot["blocks"]):
        for p, d in b["design"].items():
            data = dict(np.load(R / f"{s}_{p}_moments.npz"))
            proof, fit, check = support(**data)
            for key, v in d["methods"].items():
                for groups, side in [(fit, "fit"), (check, "check")]:
                    a = audit(groups, np.array(v["M"]))
                    for k in ("margin", "leak", "trace"):
                        assert abs(a[k] - v[side][k]) < 1.0e-8
            proof["sensitivity"] = sensitivity(
                fit + check, data["u"], lows[j * 128 : (j + 1) * 128], d["methods"]
            )
            atomic_json(T / f"{s}_block{j+1}_{p}.json", proof)
            print(s, p, proof["joint"]["relaxed_upper"], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
