"""Regenerate audit tables and figures only from complete receipts."""

from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True, parents=True)


def write(df, key):
    df.to_csv(dest / (key + ".csv"), index=False, float_format="%.7g")


colors = {
    "S": "#007c72",
    "host": "#283652",
    "forward": "#b8721f",
    "J": "#a34b65",
    "H1": "#595875",
}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.labelcolor": "#34435a",
        "text.color": "#12223c",
        "axes.spines.left": False,
        "axes.edgecolor": "#bec7cd",
        "ytick.major.size": 0,
    }
)


def save(fig, name, title, caption):
    fig.suptitle(title, x=0.05, y=0.98, ha="left", weight="bold", size=16)
    fig.text(0.05, 0.035, caption, fontsize=9, color="#425368")
    fig.subplots_adjust(left=0.065, right=0.97, top=0.77, bottom=0.23, wspace=0.32)
    fig.savefig(dest / (name + ".png"), dpi=165)
    plt.close(fig)


s = pd.read_csv(root / "sweep.csv")
a = s.query("case=='anchor' and alg=='profile'")
agg = (
    s.groupby(["case", "alg", "p0", "beta"])
    .agg(
        mean_share=("final", "mean"),
        sd=("final", "std"),
        recovery=("hit", lambda z: (z >= 0).mean()),
        grad=("grad", "mean"),
        curvature=("curvature", "mean"),
        regret=("regret", "mean"),
        bias=("bias", "mean"),
    )
    .reset_index()
)
write(agg, "sweep_summary")
b = pd.read_csv(root / "sgd.csv")
small = (
    b.query("start==.01 and step==400")
    .groupby(["rank", "method"])[["arm", "object"]]
    .mean()
    .reset_index()
)
write(small, "sgd_summary")
fig, ax = plt.subplots(1, 3, figsize=(13.4, 4.55))
for z in ax:
    z.grid(axis="y", alpha=0.25)
    z.set_axisbelow(True)
for beta, c in zip(
    sorted(a.beta.unique()), ["#a34b65", "#c27d89", "#be9645", "#50a99c", "#007c72"]
):
    u = a[a.beta == beta].groupby("p0").final
    ax[0].plot(u.mean().index, u.mean(), ".-", color=c, label=f"{beta:g}")
ax[0].set(
    title="A   End share by initialization",
    xlabel="Initial object share",
    ylabel="Mean final share",
)
ax[0].legend(title="β", ncol=2, frameon=False, fontsize=8, loc="center right")
r = a[a.p0 == 0].groupby("beta").curvature
ax[1].axhline(0, lw=0.8, color="gray")
ax[1].axvline(0.72, ls=":", color="gray")
ax[1].errorbar(
    r.mean().index,
    r.mean(),
    r.std(),
    fmt="o",
    color="#007c72",
    capsize=4,
    label="Observed ± SD",
)
ax[1].plot([0, 1], [-1.44, 0.56], "--", color="#283652", label="Population")
ax[1].set(
    title="B   Curvature at exclusion",
    xlabel="Exposed weight β",
    ylabel="Second angular derivative",
)
ax[1].legend(frameon=False, fontsize=8)
for k, m in enumerate(["H1", "J", "S"]):
    z = small[small.method == m]
    ax[2].bar(z["rank"] + 0.25 * (k - 1), z.object, 0.23, color=colors[m], label=m)
ax[2].set(
    title="C   Fresh-batch optimization",
    xticks=[1, 2, 3],
    xlabel="Code dimension",
    ylabel="Final object projection",
)
ax[2].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
ax[2].set_ylim(0, 1.25)
save(
    fig,
    "ground_truth",
    "A strong missing factor can still lose under compressed prediction",
    "20 seeds per cell. Panels A and B use empirical moments. Panel C starts at 1% for ranks 1 and 2. Rank 3 already spans all three factors.",
)
# Pair all outcomes by actual root and verify the planner mode.
records = []
panels = {}
long = []
spl = np.load(root / "split.npz")
for file in sorted((root / "out").glob("*.json")):
    tag = file.stem
    if "smoke" in tag:
        continue
    raw = json.loads(file.read_text())
    side = json.loads(
        (root / "out" / (tag + "_seed0") / "evaluation.txt.json").read_text()
    )
    mode = raw["planner"]
    p = "development" if tag.startswith("secondary_") else "official"
    assert side["actor_warmstart_effective"] == (mode == "direct") or (
        tag == "reflewm" and side["actor_warmstart_effective"] is None
    )
    ep = side["episodes"]
    keys = [(e["episode"], e["start_step"]) for e in ep]
    assert len(ep) == len(set(keys)) == 100 and panels.setdefault(p, keys) == keys
    traces = side["solver_trace"]
    slots = traces.get("candidate_sequences", 0)
    assert (slots == 0) == (mode == "direct")
    y = np.array([e["success"] for e in ep], int)
    assert y.sum() == raw["success_rate"]
    training = sum(i in spl["train"] for i, _ in keys)
    if p == "development":
        assert not training
    records.append(
        dict(
            name=tag,
            panel=p,
            mode=mode,
            success=int(y.sum()),
            starts=len(y),
            overlap=training,
            slots=slots,
            wall=side["eval_total_time"],
        )
    )
    long.extend((tag, p, i, t, int(yi)) for (i, t), yi in zip(keys, y))
runs = pd.DataFrame(records)
write(runs, "native")
L = pd.DataFrame(long, columns=["name", "panel", "episode", "start", "success"])
write(L, "roots")
paired = []
for p, group in L.groupby("panel"):
    V = group.pivot(index=["episode", "start"], columns="name", values="success")
    for name in V.columns:
        for baseline in ["host", "J", "forward"]:
            ref = name.replace("_S_", f"_{baseline}_")
            if name == ref or ref not in V:
                continue
            diff = V[name] - V[ref]
            paired.append(
                dict(
                    name=name,
                    reference=ref,
                    win=(diff > 0).sum(),
                    loss=(diff < 0).sum(),
                    delta_pp=diff.sum(),
                )
            )
if paired:
    write(pd.DataFrame(paired), "paired")
pr = pd.DataFrame(
    [json.loads(f.read_text()) for f in (root / "probes").glob("*.json")]
).sort_values(["name", "step"])
write(pr, "probes")
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.55))
for j, (key, label) in enumerate(
    [
        ("code_arm", "A   Pusher"),
        ("code_block", "B   T-block"),
        ("code_rank", "C   Effective rank"),
    ]
):
    z = ax[j]
    z.grid(axis="y", alpha=0.25)
    z.set_axisbelow(True)
    seen = set()
    for name, t in pr.groupby("name"):
        seed, m, path = name.split("_")
        if path != "normal":
            continue
        z.plot(
            t.step,
            t[key],
            ".-",
            lw=1.6,
            color=colors[m],
            label=m if m not in seen else None,
            alpha=0.88,
        )
        seen.add(m)
    if j < 2:
        z.axhline(0.5, color="gray", ls=":", lw=1)
        z.set_ylim(min(-0.35, pr[key].min() - 0.02), 1.04)
    z.set(
        title=label,
        xlim=(-2, 102),
        xlabel="One epoch completed (%)",
        ylabel="Conditional R²" if j < 2 else "Entropy rank",
    )
ax[0].legend(loc="lower right", frameon=False, ncol=2)
save(
    fig,
    "trajectories",
    "PushT visual code during ordinary training",
    "Each line is one fit. Held-out episodes, one window per episode. The dotted line is the acquisition threshold. Two consecutive readings are required.",
)
print(small.to_string(index=False))
print(runs.tail(8).to_string(index=False))
print("Max profile gradient FD difference", abs(a.grad - a.fd).max())
