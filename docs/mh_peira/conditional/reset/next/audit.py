"""CPU-only comparison of the preserved PushT evidence. No parameter selection."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(OUT.parent / "run" / f"{name}.csv")


d = (
    read("probes")
    .query("step==100")
    .merge(read("intervention"), on="name", validate="1:1")
)
d[["seed", "arm", "order"]] = d.name.str.split("_", expand=True)
d = d.merge(
    read("acquisition").assign(seed=lambda x: x.seed.astype(str))[
        ["seed", "arm", "order", "direct", "cem"]
    ],
    on=["seed", "arm", "order"],
    validate="1:1",
)
assert len(d) == 36 and d.conflicts.eq(0).all()
k = [
    "enc_block",
    "code_block",
    "code_block_rf",
    "pred_block",
    "code_arm",
    "code_rank",
    "sensitivity",
    "action_r2",
    "interaction_r2",
    "pred_auc",
    "direct",
    "cem",
]
arms = ["J", "forward", "S"]


def metrics(key):
    return d[d.arm == key].set_index(["seed", "order"])[k].sort_index()


diff = pd.concat(
    [(metrics(m) - metrics("host")).assign(method=m) for m in arms]
).reset_index()
assert len(diff) == 27 and diff[k].notna().all().all()
assert (diff.code_rank > 0).all() and (
    diff[["action_r2", "interaction_r2", "cem"]] < 0
).all().all()
diff.to_csv(OUT / "paired_latents.csv", index=False, float_format="%.7g")
d[d.order == "normal"].groupby("arm")[k].mean().to_csv(
    OUT / "ordinary.csv", float_format="%.7g"
)
rows = []
for pan, g in read("roots").groupby("panel"):
    X = g.pivot(index=["episode", "start"], columns="name", values="success")
    assert len(X) == 100
    for mode in ["direct", "cem"]:

        def outcomes(m):
            prefix = "secondary_" if pan == "development" else ""
            y = X[[f"{prefix}{s}_{m}_normal_{mode}" for s in (9501, 9502, 9503)]].values
            assert np.isin(y, [0, 1]).all()
            return y

        h = outcomes("host")
        for m in arms:
            v = outcomes(m)
            w = v > h
            l = v < h
            rows.append(
                dict(
                    panel=pan,
                    controller=mode,
                    arm=m,
                    host_wins=h.sum(),
                    wins=w.sum(),
                    losses=l.sum(),
                    net_pp=(v - h).mean() * 100,
                    win_all_3=w.all(1).sum(),
                    lose_all_3=l.all(1).sum(),
                    hindsight_max_gain_pp=100 * w.mean(),
                )
            )
r = pd.DataFrame(rows)
r.to_csv(OUT / "switches.csv", index=False, float_format="%.6g")
pairs = (
    read("intervention_roots")
    .query("name=='9501_host_normal'")
    .pivot(index="root", columns="pose", values="available")
)
assert len(pairs) == 128
print("Solvable poses per pair", pairs.sum(1).value_counts().sort_index().to_dict())
print("Increases out of nine per arm")
print(diff.groupby("method")[k].agg(lambda col: (col > 0).sum()).to_string())
print(r.query("arm=='S'").to_string(index=False))
mpl.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": "#182f46",
        "axes.labelcolor": "#24384d",
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c4cdd4",
        "ytick.major.size": 0,
    }
)
fig, axes = plt.subplots(1, 4, figsize=(14, 4.3))
fig.subplots_adjust(left=0.05, right=0.98, bottom=0.24, top=0.74, wspace=0.33)
fig.text(
    0.04,
    0.905,
    "Higher rank accompanied weaker action prediction and planning in every matched fit",
    fontsize=15,
    weight="bold",
)
colors = ["#a54660", "#b57216", "#00796c"]
for ax, col, lab in zip(
    axes,
    ["code_rank", "code_block", "action_r2", "cem"],
    [
        "Effective rank",
        "Block readout  ·  R²",
        "Action effect  ·  R²",
        "Public CEM  ·  pp",
    ],
):
    ax.axhline(0, color="#8293a0", lw=1)
    ax.grid(axis="y", color="#dae2e8", lw=0.5)
    ax.set_axisbelow(True)
    for i, m in enumerate(arms):
        for j, order in enumerate(["hi", "normal", "lo"]):
            y = diff[(diff.method == m) & (diff.order == order)][col].values
            ax.scatter(
                i + (j - 1) * 0.16 + np.array([-0.038, 0, 0.038]),
                y,
                s=35,
                marker=["^", "o", "s"][j],
                color=colors[i],
                alpha=0.83,
                edgecolors="white",
                linewidths=0.45,
            )
    ax.set(xticks=range(3), xticklabels=["J", "Forward", "CPA S"], xlim=(-0.52, 2.52))
    ax.set_title(lab, loc="left", weight="bold", pad=9)
fig.text(
    0.04,
    0.087,
    "Differences from the matched INTACT + SADL host. Each point represents one seed and order.    ▲ Predictable first     ● Ordinary     ■ Less predictable first",
    fontsize=9,
)
fig.text(
    0.04,
    0.037,
    "Starts are reused. Continuations share prefixes within a seed and order. The 27 comparisons are descriptive and statistically dependent.",
    fontsize=9,
    color="#49627a",
)
fig.savefig(OUT / "paired.png", dpi=160)
