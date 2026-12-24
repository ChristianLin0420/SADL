"""Paired upper-SD planning and prospective confirmation size."""

import json
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from .transfer import E


def contrasts(f):
    a = pd.read_csv(f / "choices.csv.gz")
    b = (
        a[a.bank == "full"]
        .groupby(["panel", "method", "head", "seed"])[["regret", "travel"]]
        .mean()
    )
    t = pd.read_csv(f / "learning.csv")
    u = t[(t.k == 4) & (t.step == 800)].pivot(
        index="seed", columns="method", values="arm"
    )
    out = {"arm_vs_free": u.adaptive - u.free}
    for panel in ["balanced", "natural"]:
        for m, h in [("adaptive", "switch"), ("adaptive", "native")]:
            for c, d in [
                ("fixed", "native"),
                ("pooled", "switch"),
                ("direct", "switch"),
                ("fixed", "switch"),
            ]:
                for y in ["regret", "travel"]:
                    if (d == "switch" and h == "native") or (
                        y == "travel" and c in ("direct", "pooled")
                    ):
                        continue
                    out["_".join([panel, h, y, c, d])] = (
                        b.loc[panel, m, h][y] - b.loc[panel, c, d][y]
                    )
    return pd.DataFrame(out)


if __name__ == "__main__":
    x = contrasts(E / "pilot")
    sd = x.std() * np.sqrt(7 / chi2.ppf(0.1, 7))
    z = norm.ppf(1 - 0.05 / 20) + norm.ppf(0.9)
    required = {
        k: int(np.ceil((z * v / (0.005 if "regret" in k else 0.01)) ** 2))
        for k, v in sd.items()
    }
    n = min(64, max(24, 8 * int(np.ceil(max(required.values()) / 8))))
    rng = np.random.default_rng(70811)
    sim = {}
    for k, v in sd.items():
        delta = 0.005 if "regret" in k else 0.01
        a = rng.normal(delta, v, (10000, n))
        sim[k] = float(
            np.mean(a.mean(1) > norm.ppf(1 - 0.05 / 20) * a.std(1, ddof=1) / np.sqrt(n))
        )
    print(n, required)
    (E / "size.json").write_text(
        json.dumps(
            dict(n=n, upper_sd=sd.to_dict(), required=required, power_sensitivity=sim),
            indent=2,
        )
    )
