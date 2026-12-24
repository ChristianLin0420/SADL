"""Post-freeze explanatory checks only. Known mixing columns never enter training."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from .eval import ROOT as E, predict
from .env import twins, sample, radius_for
from .discovery import blocks
from mh_peira_svreg.response import Response, root


def alignment():
    rows = []
    for case in ["none", "scarce", "variable", "background"]:
        for seed in range(9100, 9116):
            d = blocks(seed, case, radius_for(seed, case))
            est = Response(d["center"], seed)
            A, B = [est.block(d[i], [0])[0][0] for i in ["a", "b"]]
            M = d["center"]["mixing"].astype(float)
            R = (A @ B.T + B @ A.T) / 2
            T = est.whiten @ root(est.V, 0.5)
            V = T @ R @ T.T
            for name, S, D in [
                ("residual", R, est.U @ root(est.V, 0.5)),
                ("reward", V, est.U @ root(est.U.T @ est.C @ est.U, 0.5)),
            ]:
                lam, w = np.linalg.eigh(S)
                # Undo each standardization for this evaluation in observation coordinates.
                U = np.linalg.qr(D @ w[:, -2:])[0]
                q = np.sum((U.T @ M) ** 2, axis=0) / 2
                rows.append(
                    dict(
                        seed=seed,
                        case=case,
                        stage=name,
                        top=lam[-1],
                        second=lam[-2],
                        bottom=lam[0],
                        arm=q[:2].sum(),
                        obj=q[2:4].sum(),
                        bg=q[4:].sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(E / "modes.csv", index=False)


def examples():
    rows = []
    root = E.parents[1] / "allocation" / "evidence" / "raw"
    if not root.exists():
        root = Path("base") / root
    for case in ["scarce", "joint"]:
        s = 7200
        r = json.loads((root / case / "CheckCPA.json").read_text())["metrics"][0][
            "radius"
        ]
        w = {
            k: v[0].astype(float)
            for k, v in np.load(root / case / "CheckCPA.npz").items()
        }
        tr, ev = [sample(s, case, r, i, 16) for i in (51, 52)]
        W = w["encoder"].T
        X = tr["observations"].reshape(-1, 32) @ W
        Y = tr["states"].reshape(-1, 8)[:, 2:4]
        B = np.linalg.lstsq(X - X.mean(0), Y - Y.mean(0), rcond=None)[0]
        x, u, t, g = twins(ev, s, case)
        for label, name in enumerate(["hit", "near", "far"]):
            j = np.flatnonzero(g == label)[0]
            z = np.repeat((x[j] @ W)[None], 2, 0)
            for k in range(5):
                z = predict(w, z, u[j, :2, k])
                if k in (0, 4):
                    future = t[k + 1][j, :2]
                    for stage, out in [
                        ("oracle", future[:, 2:4]),
                        ("encoded", future @ ev["mixing"].T @ W @ B),
                        ("predicted", z @ B),
                    ]:
                        rows.append(
                            dict(
                                case=case,
                                seed=s,
                                start=j,
                                group=name,
                                h=k + 1,
                                stage=stage,
                                dx=out[0, 0] - out[1, 0],
                                dy=out[0, 1] - out[1, 1],
                            )
                        )
    pd.DataFrame(rows).to_csv(E / "examples.csv", index=False)


if __name__ == "__main__":
    examples()
    alignment()
