import numpy as np
from mh_peira_svreg.response import Response, overlap
from experiments.linear_dynamics.runner import write_json
from .env import sample, radius_for


def estimate(d, s, perms=1):
    obj = Response(d["center"], s)
    a, h = obj.block(d["a"], range(perms + 1))
    b, j = obj.block(d["b"], range(perms + 1))

    def cross(x, y):
        return (x @ y.T + y @ x.T) * 0.5

    true = cross(a[0], b[0])
    info = dict(
        agreement=overlap(a[0], b[0]),
        null=[overlap(x, y) for x, y in zip(a[1:], b[1:])],
        top=np.linalg.eigvalsh(true)[-1],
        bottom=np.linalg.eigvalsh(true)[0],
        null_top=[np.linalg.eigvalsh(cross(x, y))[-1] for x, y in zip(a[1:], b[1:])],
        plain=np.linalg.norm(cross(h, j)),
        center_norm=np.linalg.norm(obj.center),
        bias_bound=np.linalg.norm((obj.coef[-2:] @ obj.std))
        * np.linalg.norm(obj.center),
    )
    return obj.C, obj.matrix(a[0], b[0]), obj.matrix(a[1], b[1]), info


def blocks(s, case, r):
    return {
        key: sample(s, case, r, off, n)
        for key, off, n in [("center", 60, 64), ("a", 61, 128), ("b", 62, 128)]
    }


if __name__ == "__main__":
    allrows = {}
    for case in ["none", "scarce", "background", "variable"]:
        rows = []
        for s in range(9100, 9116):
            d = blocks(s, case, radius_for(s, case))
            info = estimate(d, s, 40)[-1]
            info["seed"] = s
            rows.append(info)
        null = np.mean([r["null"] for r in rows], 0)
        avg = np.mean([r["agreement"] for r in rows])
        print(
            case,
            avg,
            np.quantile(null, 0.95),
            np.mean([r["top"] for r in rows]),
            np.mean([r["null_top"] for r in rows]),
            flush=True,
        )
        allrows[case] = rows
        write_json("../discovery.json", allrows)
