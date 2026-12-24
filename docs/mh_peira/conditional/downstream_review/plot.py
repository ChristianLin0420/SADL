from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

D = Path(__file__).resolve().parent
d = pd.read_csv(D / "rates.csv")
navy, grey, green, orange = "#142f48", "#6b7f91", "#008272", "#be4d27"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccd6d9",
        "xtick.color": grey,
        "ytick.color": navy,
        "ytick.major.size": 0,
    }
)
f, axes = plt.subplots(1, 2, figsize=(11.7, 4.4))
f.subplots_adjust(left=0.17, right=0.98, bottom=0.24, top=0.76, wspace=0.15)
f.text(
    0.02,
    0.93,
    "PushT   /   The same scorer behaves differently across action banks",
    fontsize=15,
    weight="bold",
)
f.text(
    0.02,
    0.85,
    "Stored 25-step outcomes, 32 choices per start. Each pose is scored separately. The archived CPA exchange was forced.",
    fontsize=10,
)
for i, (tag, a) in enumerate(zip(["natural", "paired"], axes)):
    a.set_title(["A    Natural starts", "B    Paired pose stress test"][i], pad=12)
    x = (
        d[d.panel == tag]
        .set_index("method")
        .loc[["joint", "original", "state", "uniform_shared", "nearest_mean"], "pose"]
        .values
        * 100
    )
    a.set_axisbelow(True)
    a.grid(axis="x", c="#e4e9ed")
    y = np.arange(5)[::-1]
    a.barh(y, x, height=0.65, color=[green, navy, grey, orange, orange])
    for yy, v in zip(y, x):
        a.text(v + 1, yy, f"{v:.2f}", va="center", fontsize=10, weight="bold")
    a.set_yticks(
        y,
        (
            ["CPA", "Unchanged", "State only", "Uniform draw", "Nearest to mean"]
            if not i
            else [""] * 5
        ),
    )
    a.set_xlim(0, 69)
    a.set_xticks([0, 15, 30, 45, 60])
    a.set_xlabel("Success per pose (%)")
f.text(
    0.02,
    0.036,
    "Orange controls use no images. The nearest-to-mean rule exploits the structure of the supplied bank. These are open-loop diagnostics.",
    color=grey,
    fontsize=10,
)
for ext in ["png", "pdf"]:
    f.savefig(D / f"controls.{ext}", dpi=180)
