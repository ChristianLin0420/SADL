"""Evaluate matched two-choice and full selectors on paired futures."""

import pandas as pd
import numpy as np
from .train import E, methods, radii, SEEDS
from experiments.budget.evaluate import natural
from experiments.use.replay import tasks


def rollout(w, x, u, bilinear):
    z = np.repeat((x @ w["encoder"].T)[:, None], 32, 1)
    for j in range(5):
        a = u[:, :, j]
        v = (
            np.tanh(np.concatenate([z, a], -1) @ w["first"].T + w["b1"]) @ w["second"].T
            + w["b2"]
        )
        if bilinear:
            v += (z[..., None] * a[..., None, :]).reshape(96, 32, 8) @ w["mod"]
        z = v
    return z


def run():
    old = pd.read_csv(E.parents[1] / "budget/evidence/new/choices.csv.gz")
    out = []
    ix = np.arange(96)
    norm = lambda x: np.linalg.norm(x, axis=-1)
    for s, r in zip(SEEDS, radii):
        weights = dict(np.load(E / "weights" / f"4_{s}.npz"))
        for panel, o in [("balanced", 318), ("natural", 320)]:
            x, start, gs, goal, u, y, M, paths = (
                natural(s, r) if o == 320 else tasks(s, "scarce", r, o)
            )
            a = old[(old.seed == s) & (old.panel == panel) & (old.model == "C10")]
            z = [a[a.method == key].sort_values("task") for key in ("whole", "paired")]
            pairs = np.stack(
                [
                    np.stack([b[k].to_numpy() for b in z], -1)
                    for k in ["action", "opposite"]
                ]
            )
            real = norm(y[None, ..., 2:4] - gs[:, :, None, 2:4])
            for b in z:
                assert np.allclose(
                    b.regret,
                    real[0, ix, b.action] - real[0].min(-1),
                    atol=1e-10,
                    rtol=0,
                )
            arm = norm(y[..., :2] - start[:, None, :2])
            yy = paths(np.random.default_rng(s + o * 1000000 + 500000000), 128)
            phys = norm(yy[..., 2:4] - gs[0, None, :, None, 2:4]).mean(0)
            for j, name in enumerate(methods):
                w = {
                    k: v[j].astype(float)
                    for k, v in weights.items()
                    if k not in ("methods", "mask")
                }
                end = rollout(w, x, u, name == "bilinear")
                score = norm(end[None] - (goal @ w["encoder"].T)[:, :, None])
                paircost = np.take_along_axis(score, pairs, -1)
                for bank, choices in [
                    ("full", score.argmin(-1)),
                    (
                        "pair",
                        np.take_along_axis(pairs, paircost.argmin(-1)[..., None], -1)[
                            ..., 0
                        ],
                    ),
                ]:
                    c, mirror = choices
                    dist = real[0, ix, c]
                    baseline = real[0, ix, pairs[0, :, 0]]
                    possible = (
                        np.take_along_axis(real[0], pairs[0], 1)
                        if bank == "pair"
                        else real[0]
                    )
                    out.append(
                        pd.DataFrame(
                            dict(
                                seed=s,
                                method=name,
                                panel=panel,
                                bank=bank,
                                task=ix,
                                choice=c,
                                opposite=mirror,
                                regret=dist - real[0].min(1),
                                avoidable=dist - possible.min(1),
                                expected=phys[ix, c] - phys.min(1),
                                available=possible.min(1) <= 0.2,
                                hit=dist <= 0.2,
                                travel=arm[ix, c],
                                harm=dist > baseline + 1e-10,
                                change=c != pairs[0, :, 0],
                                duplicate=pairs[0, :, 0] == pairs[0, :, 1],
                                gap=z[0].gap.to_numpy(),
                                delta=dist - baseline,
                                mirror=0.5
                                * (
                                    real[0, ix, mirror]
                                    - dist
                                    + real[1, ix, c]
                                    - real[1, ix, mirror]
                                ),
                            )
                        )
                    )
    pd.concat(out).to_csv(E / "choices.csv.gz", index=False)


if __name__ == "__main__":
    run()
