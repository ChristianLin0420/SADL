"""Translate the Cube diagnostic to mm and audit joint signs, spectra and event histories."""

import numpy as np
import pandas as pd
from .analysis import C, P, O, read, table, save, effects, inputs, dump


def main():
    x = table(O / "visual_endpoints.csv")
    cu = x[x.study == "Cube"].copy()
    data = read(C / "data.json")
    sigma = data["support"]["test"]["height_sd"] * 1000
    # RMSE of the time-bin template, then normalized residual probes.
    scale = sigma * np.sqrt(1 - cu.Z_time_height)
    cu["clock_mm"] = scale
    cu["clock_arm_mm"] = scale * np.sqrt(1 - cu.Z_time_arm)
    cu["clock_feature_mm"] = scale * np.sqrt(1 - cu.Z_residual)
    cu["clock_arm_feature_mm"] = scale * np.sqrt(1 - cu.Z_time_arm - cu.Z_beyond_arm)
    cu["increment_total"] = (1 - cu.Z_time_height) * cu.Z_beyond_arm
    cu["absolute_gain_mm"] = cu.clock_arm_mm - cu.clock_arm_feature_mm
    mm = save(
        "physical_scale",
        cu[
            [
                "seed",
                "arm",
                "clock_mm",
                "clock_arm_mm",
                "clock_feature_mm",
                "clock_arm_feature_mm",
                "increment_total",
                "absolute_gain_mm",
            ]
        ],
    )
    save("physical_effects", effects(mm, ["EA", "LA", "SA"], "Cube")[0])
    signs = []
    for st, keys, body, other, geom in [
        ("Cube", ["EA", "LA", "SA"], "Z_cube_error", "Z_arm_error", "Z_rho"),
        ("PushT", ["EA", "ML"], "Z_agent_error", "Z_block_error", "Z_rho_full"),
    ]:
        for k in keys:
            a, b = [
                x[(x.study == st) & (x.arm == j)]
                .set_index("seed")
                .select_dtypes("number")
                for j in k
            ]
            delta = a - b
            for seed, g in delta.iterrows():
                row = dict(
                    study=st,
                    key=k,
                    seed=seed,
                    first_gain=-g[body],
                    second_gain=-g[other],
                    both_improve=int(g[body] < 0 and g[other] < 0),
                    rank_delta=g.Z_rank,
                    distance_delta=g[geom],
                )
                if st == "Cube":
                    row.update(
                        raw=g.Z_height,
                        residual=g.Z_residual,
                        beyond=g.Z_beyond_arm,
                        raw_up_residual_down=int(g.Z_height > 0 and g.Z_residual < 0),
                        residual_up_geometry_down=int(g.Z_residual > 0 and g.Z_rho < 0),
                    )
                signs.append(row)
    save("joint_signs", signs)
    specs = table(C / "spectra.csv")
    out = []
    for (s, a, site), q in specs.groupby(["seed", "arm", "site"]):
        ev = q.sort_values("component").value.to_numpy().clip(0)
        assert len(ev) == 192
        f = ev[ev > 0] / ev.sum()
        er = np.exp(-f @ np.log(f))
        np.testing.assert_allclose(
            er, cu.loc[(cu.seed == s) & (cu.arm == a), site + "_rank"], rtol=1e-6
        )
        out.append(
            dict(
                seed=s,
                arm=a,
                site=site,
                rank=er,
                leading=f[0],
                first_four=f[:4].sum(),
                components90=1 + np.searchsorted(np.cumsum(f), 0.9),
            )
        )
    save("concentration", out)
    ev = table(C / "events.csv").query("site=='Z' and split=='test'")
    cases = ev[((ev.arm == "E") & ev.lost.notna()) | ((ev.arm == "L") & ev.retained)]
    assert len(cases) == 6
    save(
        "cases",
        cases.merge(
            cu[
                [
                    "seed",
                    "arm",
                    "Z_mid",
                    "Z_height",
                    "H_height",
                    "Z_rbf_height",
                    "H_rbf_height",
                    "Z_arm",
                    "Z_residual",
                    "Z_beyond_arm",
                    "Z_cube_error",
                    "Z_arm_error",
                    "Z_rho",
                    "norm_peak",
                ]
            ],
            on=["seed", "arm"],
        ),
    )
    dump("control_inputs", inputs)


if __name__ == "__main__":
    main()
