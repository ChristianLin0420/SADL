"""Historical paired differences. Crossed normal planning approximation, not test inference."""

import numpy as np
from pathlib import Path
from scipy.stats import norm
import json

D = Path("docs/mh_peira/conditional/timing")
old = D.parent / "decision"
table = np.load(old / "choices.npz")
c = dict(zip(map(tuple, table["columns"]), table["choices"].T))
y = np.load(old / "endpoints.npz")["outcomes"][:, :, 9].astype(float)


def get(k):
    return y[np.arange(256), c[k, "switch"].reshape(10, 256)]


x = get("CPA") - get("H1")
e = x - x.mean(1, keepdims=True) - x.mean(0) + x.mean()
v = (e**2).sum() / (9 * 255)
s = max(0, x.mean(1).var(ddof=1) - v / 256)
t = max(0, x.mean(0).var(ddof=1) - v / 10)
rng = np.random.default_rng(274)
rows = []
for frac in (1, 0.8, 0.5):
    for disagreement in (abs(x).mean(), 0.3):
        factor = disagreement / abs(x).mean()
        # Sample numbers of active pairs. Zero effect on an inactive pair.
        n = rng.binomial(10, frac, 100000)
        se = np.sqrt(factor * (s / 10 + t / 512 + v / 5120))
        effect = 0.03 * n / 10 + se * rng.standard_normal(len(n))
        z = norm.isf(0.025 / 20)
        rows.append(
            dict(
                active=frac,
                disagreement=disagreement,
                se=se,
                unadjusted=float((effect > 1.96 * se).mean()),
                family=float((effect > z * se).mean()),
                mde80_all_active=(z + norm.ppf(0.8)) * se,
            )
        )
d = dict(
    source="archived CPA vs H1",
    seed=s,
    task=t,
    residual=v,
    scenarios=rows,
    design="estimation only",
)
(D / "power.json").write_text(json.dumps(d, indent=2))
print(rows[:2])
