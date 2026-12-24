from .replay import capacity
from .targets import ROOT
import pandas as pd

rows = []
for r in pd.read_csv(ROOT / "scarce_11000.csv").itertuples():
    b, B, t = capacity(r.seed, r.radius)
    rows.append(dict(seed=r.seed, at97=b, at94=min(B - 0.94 * t)))
df = pd.DataFrame(rows)
print(df.mean())
df.to_csv(ROOT / "capacity.csv", index=False)
