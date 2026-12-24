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
    if "smoke" in tag or " " in tag:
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
    [
        json.loads(f.read_text())
        for f in (root / "probes").glob("*.json")
        if " " not in f.name
    ]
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
# Cluster physical twins. Never treat the 4,096 rollouts as independent scenes.
rows = []
byroot = []
bank = None
for path in sorted(root.glob("cross_*.npz")):
    if " " in path.name:
        continue
    name = path.stem[6:]
    v = np.load(path)
    hit = (v["hits"] > 0).astype(float)
    if bank is None:
        bank = hit
    else:
        np.testing.assert_array_equal(bank, hit)
    assert hit.shape == (128, 2, 16)
    reach = hit.max(-1)
    conflicts = (reach.min(1) > 0) & ((hit[:, 0] * hit[:, 1]).sum(1) == 0)
    r = dict(
        name=name,
        oracle=reach.mean(),
        uniform=hit.mean(),
        conflicts=int(conflicts.sum()),
        sensitivity=v["sensitivity"].mean(),
        action_r2=1 - v["mse"].sum() / v["effect"].sum(),
        interaction_r2=1 - v["residual"].sum() / v["interaction"].sum(),
    )
    vals = {}
    for key in ["pred", "realized", "swap", "action"]:
        score = v[key]
        chosen = score.argmin(-1)
        got = np.take_along_axis(hit, chosen[..., None], axis=2)[..., 0]
        vals[key] = got
        r[key] = got.mean()
        r[key + "_conflict"] = got[conflicts].mean() if conflicts.any() else np.nan
        pos = hit[:, :, :, None] * (1 - hit[:, :, None, :])
        order = score[:, :, :, None] - score[:, :, None, :]
        denom = pos.sum((2, 3))
        mask = denom > 0
        r[key + "_auc"] = (
            (pos * ((order < 0) + 0.5 * (order == 0))).sum((2, 3))[mask] / denom[mask]
        ).mean()
    rows.append(r)
    for j in range(128):
        for p in (0, 1):
            byroot.append(
                dict(
                    name=name,
                    root=j + 126000,
                    pose=p,
                    conflict=int(conflicts[j]),
                    available=reach[j, p],
                    **{k: arr[j, p] for k, arr in vals.items()},
                )
            )
if rows:
    write(pd.DataFrame(rows), "intervention")
    write(pd.DataFrame(byroot), "intervention_roots")
pressure = [
    row
    for f in root.glob("pressure_*.json")
    if " " not in f.name
    for row in json.loads(f.read_text())
]
if pressure:
    write(pd.DataFrame(pressure), "pressure")
# Compare all three paired contrasts with a shared root bootstrap across fits.
if paired:
    wide = []
    for panel, group in L.groupby("panel"):
        V = group.pivot(index=["episode", "start"], columns="name", values="success")
        pref = "secondary_" if panel == "development" else ""
        for which in ("normal", "lo", "hi"):
            for mode in ("direct", "cem"):
                for method in ["host", "J", "forward"]:
                    diff = []
                    for seed in (9501, 9502, 9503):
                        name = f"{pref}{seed}_S_{which}_{mode}"
                        other = name.replace("_S_", f"_{method}_")
                        if name in V and other in V:
                            diff.append((V[name] - V[other]).to_numpy())
                    if not diff:
                        continue
                    a = np.stack(diff)
                    rnd = np.random.default_rng(9535)
                    boot = (
                        a[
                            rnd.integers(len(a), size=(10000, len(a), 1)),
                            rnd.integers(a.shape[1], size=(10000, 1, a.shape[1])),
                        ].mean((1, 2))
                        * 100
                    )
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    wide.append(
                        dict(
                            panel=panel,
                            order=which,
                            mode=mode,
                            control=method,
                            nfits=len(a),
                            delta_pp=100 * a.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    write(pd.DataFrame(wide), "comparisons")
    fig, ax = plt.subplots(1, 4, figsize=(15.5, 4.6))
    for z in ax:
        z.grid(axis="y", alpha=0.25)
        z.set_axisbelow(True)
    for z, (p, m) in zip(
        ax,
        [
            ("official", "direct"),
            ("official", "cem"),
            ("development", "direct"),
            ("development", "cem"),
        ],
    ):
        keys = ["host", "J", "forward", "S"]
        for i in range(9501, 9504):
            names = [
                ("secondary_" if p == "development" else "") + f"{i}_{k}_normal_{m}"
                for k in keys
            ]
            y = runs.set_index("name").success.reindex(names)
            xx = np.arange(4) + (i - 9502) * 0.065
            z.plot(xx, y, color="#b2b8c2", lw=1, zorder=1)
            z.scatter(xx, y, c=[colors[k] for k in keys], s=34, zorder=3)
        z.set_ylim(43, 94)
        z.set(
            title=("Public" if p == "official" else "Disjoint") + " · " + m.upper(),
            xticks=range(4),
            xticklabels=keys,
            ylabel="Successes / 100",
        )
    save(
        fig,
        "controllers",
        "PushT final checkpoints on identical starts",
        "Each line connects one training seed. Both panels use 100 starts. Public includes training episodes. Disjoint excludes training episodes.",
    )

# Link forks to their exact parent. Evaluate the two-consecutive-log rule.
order_rows = []
for name, track in pr.groupby("name"):
    seed, arm, order = name.split("_")
    if arm == "prefix" or track.step.max() != 100:
        continue
    t = track
    if order != "normal":
        t = pd.concat([pr[pr.name == f"{seed}_prefix_{order}"], track]).sort_values(
            "step"
        )
    assert list(t.step) == [0, 2, 5, 10, 20, 40, 60, 80, 100]
    row = dict(seed=seed, arm=arm, order=order)
    for tag, paired_tag in [("block", "arm"), ("arm", "block")]:
        y = t["code_" + tag].to_numpy()
        other = t["code_" + paired_tag].to_numpy()
        ok = (y >= 0.5) & (y > t["code_" + tag + "_null"].to_numpy())
        acq = np.flatnonzero(ok[1:] & ok[:-1]) + 1
        row[tag + "_acquired"] = int(t.step.iloc[acq[0]]) if len(acq) else -1
        row[tag + "_loss"] = False
        for k in acq:
            for j in range(k + 1, len(t) - 1):
                if (
                    max(y[j : j + 2]) <= y[k] - 0.15
                    and min(other[j : j + 2]) >= other[k] - 0.03
                ):
                    row[tag + "_loss"] = True
        row["pusher" if tag == "arm" else tag] = y[-1]
    row["rank"] = t.code_rank.iloc[-1]
    for mode in ("direct", "cem"):
        match = runs[runs.name == name + "_" + mode]
        if len(match):
            row[mode] = int(match.success.iloc[0])
    order_rows.append(row)
summary = pd.DataFrame(order_rows)
write(summary, "acquisition")
freq = summary.copy()
for col in ["block_acquired", "arm_acquired"]:
    freq[col] = freq[col] >= 0
write(freq.groupby(["order", "arm"]).mean(numeric_only=True).reset_index(), "means")
keys = ["host", "J", "forward", "S"]
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.6))
for i, key in enumerate(["block", "pusher", "cem"]):
    z = ax[i]
    z.grid(axis="y", alpha=0.25)
    z.set_axisbelow(True)
    for j, arm in enumerate(keys):
        for k, seed in enumerate(["9501", "9502", "9503"]):
            v = (
                summary[(summary.seed == seed) & (summary.arm == arm)]
                .set_index("order")[key]
                .reindex(["hi", "lo"])
            )
            xx = j + np.array([-0.17, 0.17]) + (k - 1) * 0.027
            z.plot(xx, v, color=colors[arm], alpha=0.65)
            z.scatter(xx[0], v.iloc[0], color=colors[arm], s=24)
            z.scatter(
                xx[1], v.iloc[1], color="white", edgecolor=colors[arm], s=24, zorder=3
            )
    z.set(
        title=["A   Block readout", "B   Pusher readout", "C   Public CEM"][i],
        ylabel="Conditional R²" if i < 2 else "Successes / 100",
        xticks=range(4),
        xticklabels=keys,
    )
save(
    fig,
    "orders",
    "Identical examples, reversed exposure during the first 20%",
    "Filled points start with predictable commands. Open points start with less predictable commands. Lines pair the same training seed. Each fork shares the last 80% of examples.",
)
if len(pressure):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.6))
    q = pd.DataFrame(pressure)
    q["arm"] = q.fit.str.split("_").str[1]
    for z in ax:
        z.grid(axis="y", alpha=0.25)
        z.set_axisbelow(True)
    for arm in ["J", "forward", "S"]:
        agg = q[q.arm == arm].groupby("mark")
        for j, key in enumerate(["ratio", "cosine"]):
            t = agg[key].median()
            ax[j].plot(t.index, t.values, ".-", label=arm, color=colors[arm])
            ax[j].fill_between(
                t.index,
                agg[key].quantile(0.25).values,
                agg[key].quantile(0.75).values,
                color=colors[arm],
                alpha=0.1,
            )
    ax[0].axhline(1, color="gray", ls=":")
    ax[0].set(
        title="A   Relative encoder gradient",
        xlabel="One epoch completed (%)",
        ylabel="Auxiliary norm / host norm",
        yscale="log",
    )
    ax[0].legend(frameon=False)
    ax[1].axhline(0, color="gray", ls=":")
    ax[1].set(
        title="B   Alignment with host",
        xlabel="One epoch completed (%)",
        ylabel="Gradient cosine",
    )
    inter = pd.DataFrame(rows)
    normal = summary[summary.order == "normal"]
    for arm in keys:
        f = normal[normal.arm == arm]
        ax[2].scatter(f.block, f.cem, s=36, color=colors[arm], label=arm)
    ax[2].set(
        title="C   Decodability and planning",
        xlabel="T-block conditional R²",
        ylabel="CEM successes / 100",
    )
    ax[2].legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    ax[2].set_ylim(48, 95)
    save(
        fig,
        "gradients",
        "An initial gradient match does not persist",
        "Median and interquartile range across three seeds and three diagnostic batches per seed. Each point in C is a final model. Relationships are descriptive.",
    )
components = pd.concat(
    [pd.read_csv(root / f"components{i}.csv") for i in range(2)], ignore_index=True
)
write(components, "components")
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.6))
for z in ax:
    z.grid(axis="y", alpha=0.25)
    z.set_axisbelow(True)
for i, arm in enumerate(keys):
    c = components[
        (components.score == "S") & components.fit.str.contains("_" + arm + "_")
    ]
    means = c.groupby("fit")[["passive", "action"]].mean()
    ax[0].bar(
        i,
        means.passive.mean() * 1e3,
        color="#51667e",
        label="Constant" if i == 0 else None,
    )
    ax[0].bar(
        i,
        means.action.mean() * 1e3,
        bottom=means.passive.mean() * 1e3,
        color="#007c72",
        label="Action" if i == 0 else None,
    )
    t = inter[inter.name.str.contains("_" + arm + "_normal")]
    for j, key in enumerate(["action_r2", "interaction_r2"]):
        z = ax[j + 1]
        z.axhline(0, color="#aaaaaa", ls=":", lw=0.5)
        z.scatter(i + np.linspace(-0.08, 0.08, len(t)), t[key], s=34, color=colors[arm])
        z.hlines(t[key].mean(), i - 0.22, i + 0.22, color=colors[arm])
ax[0].legend(frameon=False, fontsize=8)
for z, label, axis in zip(
    ax,
    ["A   Exposed score", "B   Action effect", "C   Pose × command effect"],
    ["Mean score × 1,000", "Centered prediction R²", "Interaction R²"],
):
    z.set(title=label, ylabel=axis, xticks=range(4), xticklabels=keys)
save(
    fig,
    "effects",
    "Higher alignment did not improve action-conditioned prediction",
    "A uses the same score on all final models. B and C use cloned scenes with the same commands. Each point is a training seed. Zero predicts no variation.",
)
