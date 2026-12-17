"""Read-only analysis of the archived CPA run plus new CPU simulations.
Run as a module from the repository root.
"""

from pathlib import Path


import numpy as np
import pandas as pd

OUT = Path("docs/mh_peira/conditional/preservation/evidence")
from experiments.linear_dynamics.env import DynamicsConfig, generate  # noqa: E402

EVIDENCE = OUT.parents[1] / "evidence"
# Use one common weight per comparison for a guarantee under an average floor.
T = np.linspace(0, 4, 4001)
W = np.sqrt(np.column_stack((T, T, np.ones_like(T), np.ones_like(T))))
FLOOR = 0.93


def support(c):
    # D C D and Y D^2 Y^T share their nonzero spectrum.
    return (
        np.linalg.eigvalsh(c[None, :, :] * W[:, :, None] * W[:, None, :])[:, 1:].sum(1)
        / 2
    )


def main():
    scarce = pd.read_csv(EVIDENCE / "confirm/scarce.csv").query("step==600")
    h1 = scarce.query("method=='H1'").sort_values("seed")
    assert len(h1) == h1.seed.nunique() == 20
    archived = pd.read_csv(EVIDENCE / "capacity.csv").set_index("seed")
    assert np.isclose((support(np.eye(4)) - T * FLOOR).min(), 0.57)
    points, results = [], []
    for label, n, offset in [
        ("Archive", 12, 3_000_000),
        ("Fresh 12", 12, 7_000_000),
        ("Fresh 64", 64, 7_500_000),
        ("Fresh 256", 256, 8_000_000),
        ("Fresh 1024", 1024, 9_000_000),
    ]:
        curves = []
        for r in h1.itertuples():
            d = generate(
                r.seed + offset,
                n,
                129,
                radius=r.radius,
                config=DynamicsConfig(burnin=256),
            )
            c = np.corrcoef(d["states"][:, :, :4].reshape(-1, 4).T)
            b = support(c)
            if label == "Archive":
                np.testing.assert_allclose(
                    b[1000], archived.at[r.seed, "bound"], atol=1e-8, rtol=0
                )
                rows = scarce[scarce.seed == r.seed]
                assert all(
                    np.min(b - T * m.arm - m.obj) >= -1e-6 for m in rows.itertuples()
                )
            curves.append(b)
        curves = np.array(curves)
        j = np.argmin(curves.mean(0) - T * FLOOR)
        cap = curves[:, j] - T[j] * FLOOR
        inverse = ((curves[:, 1:] - 0.70) / T[1:]).min(1)
        # Success implies arm <= inverse. On failures arm <=1.
        max_joint = np.count_nonzero(
            np.cumsum(np.sort(np.maximum(1 - inverse, 0)))
            <= len(h1) * (1 - FLOOR) + 1e-10
        )
        for i, seed in enumerate(h1.seed):
            points.append(
                dict(
                    sample=label,
                    seed=seed,
                    episodes=n,
                    generator_seed=seed + offset,
                    weight=T[j],
                    component=cap[i],
                    individual_object_cap=(curves[i] - T * FLOOR).min(),
                    max_arm_if_object_70=inverse[i],
                    unweighted_sum_cap=curves[i, 1000],
                )
            )
        results.append(
            dict(
                sample=label,
                episodes=n,
                weight=T[j],
                mean_object_upper=cap.mean(),
                sd_components=cap.std(ddof=1),
                max_individual_cap=(curves - T * FLOOR).min(1).max(),
                max_mean_arm_if_all_object_70=inverse.mean(),
                joint_count_upper=max_joint,
            )
        )
    out = pd.DataFrame(results)
    out.to_csv(OUT / "bounds.csv", index=False)
    pd.DataFrame(points).to_csv(OUT / "seed_bounds.csv", index=False)
    print(out.to_string(index=False))
    print("Archive, exact H1 mean less .05", h1.arm.mean() - 0.05)


if __name__ == "__main__":
    main()
