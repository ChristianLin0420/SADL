"""Optimistic per-fit scalar ceiling under validation target squared error."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path("docs/mh_peira/conditional/repair")
v = pd.read_csv(H / "fits.csv")
z = v[v.cosine.notna()].copy()
z["optimal_scale"] = z.cosine.clip(lower=0) / z.relative_norm
z["max_fraction_explained"] = z.cosine.clip(lower=0) ** 2
z["unit_improves"] = 2 * z.cosine > z.relative_norm
assert np.allclose(
    1 + z.relative_norm**2 - 2 * z.relative_norm * z.cosine,
    z.teacher_error_ratio,
    atol=2e-6,
)
z[
    [
        "method",
        "seed",
        "domain",
        "cosine",
        "relative_norm",
        "optimal_scale",
        "max_fraction_explained",
        "unit_improves",
    ]
].to_csv(H / "alignment.csv", index=False, float_format="%.9g")
for k in ["paired", "paired_off", "center"]:
    print(k, z[z.method == k].groupby("domain").max_fraction_explained.mean() * 100)
