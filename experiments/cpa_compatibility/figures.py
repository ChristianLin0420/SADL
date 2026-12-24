"""Recreate the research figures and cross-check analytic and observed counts."""

import pandas as pd, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import O, seeds
import json


def many(key):
    return pd.concat([pd.read_csv(f) for f in sorted(O.glob(key))], ignore_index=True)


def export(x, k):
    x.to_csv(O / (k + ".csv"), index=False, lineterminator="\n")


def save(fig, k):
    fig.savefig(O / (k + ".png"), dpi=175, bbox_inches="tight")
    fig.savefig(O / (k + ".pdf"), bbox_inches="tight")
    plt.close(fig)


blue, green, orange, ink = "#467ba2", "#007e70", "#c15e2c", "#152e46"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b4c4d3",
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.titlepad": 13,
        "axes.labelsize": 9,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "ytick.major.size": 0,
        "font.size": 9,
        "legend.frameon": False,
    }
)


def plot():
    phase = many("phase?.csv")
    assert len(phase) == 7200
    print(
        "phase max error",
        max(abs(phase.expected - phase.achieved)),
        max(abs(phase.dual - phase.achieved)),
    )
    x = many("contact?.csv")
    export(
        x.groupby(["method", "shift"], as_index=False)[
            ["regret", "both_eps", "blind_regret", "effect_mse"]
        ].mean(),
        "contact_summary",
    )
    z = []
    for shift, g in x.groupby("shift"):
        for metric in ["regret", "both_eps", "effect_mse"]:
            p = g.pivot(index="seed", columns="method", values=metric)
            d = (p.conditional - p["global"]).values
            l, u = np.quantile(
                np.random.default_rng(2537).choice(d, (20000, len(d))).mean(1),
                [0.025, 0.975],
            )
            z.append(dict(shift=shift, metric=metric, delta=d.mean(), lo=l, hi=u))
    export(pd.DataFrame(z), "contact_delta")
    ex = (
        pd.read_csv(O / "exact.csv")
        .groupby(["radius", "mode"], as_index=False)[
            ["individual", "optimum", "learned"]
        ]
        .mean()
    )
    export(ex, "exact_summary")
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.05), layout="constrained")
    a, b, c = axs
    for ax in axs:
        ax.grid(axis="y", color="#dfe8ef", linewidth=0.7)
    r = np.linspace(-1, 1, 501)
    a.plot(r, np.sqrt((1 - r) / 2), color=green, label="Theory")
    p = phase.query("alignment==-1 and free==1 and object==1 and R==1 and seed==0")
    a.scatter(p.rho, p.achieved, color=ink, s=24, label="Measured", zorder=3)
    a.axhline(0, color=blue, ls="--", label="Global")
    a.set(
        title="A    Opposing constraints",
        xlabel="Context cosine",
        ylabel="Best margin / radius",
        ylim=(-0.08, 1.1),
    )
    a.legend(fontsize=8, loc="lower left")
    for label, k, col in [
        ("Global", "global", blue),
        ("Conditional", "conditional", green),
    ]:
        t = ex[ex["mode"] == k]
        b.plot(t.radius, t.optimum, color=col, marker="o", label=label + " optimum")
        b.plot(
            t.radius,
            t.learned,
            color=col,
            marker="x",
            ls="--",
            label=label + " learned",
        )
    b.set(
        title="B    Complete action banks",
        xlabel="Update radius",
        ylabel="Mean scenes solved out of 24",
        ylim=(-1, 25),
    )
    b.legend(
        fontsize=7,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.04),
        columnspacing=0.7,
    )
    xx = np.arange(2)
    for label, k, col, dx in [
        ("Global", "global", blue, -0.18),
        ("Conditional", "conditional", green, 0.18),
    ]:
        v = x[x.method == k].groupby("shift").both_eps.mean().values * 100
        c.bar(xx + dx, v, 0.33, color=col, label=label)
        for t, y in zip(xx + dx, v):
            c.text(t, y + 1.5, f"{y:.1f}", ha="center", color=col, weight="bold")
    c.set(
        title="C    Stochastic contact",
        ylabel="Both poses within 0.01 of best (%)",
        ylim=(0, 101),
        xticks=xx,
        xticklabels=["Original", "Shifted"],
    )
    c.legend(fontsize=8, loc="upper right")
    save(fig, "theory")
    j = many("joint75??.csv")
    ora = many("oracle75??.csv")
    assert len(ora) == 2048 and ora.iloc[:, 3].min() == 0
    tab = ora.pivot(index=["seed", "scene"], columns="feature", values=ora.columns[3])
    data = []
    for s in seeds:
        tr = tab.loc[s]
        t = j[j.seed == s].set_index("method")
        assert (t.individual == tr.h.sum()).all()
        pr = pd.read_csv(O / f"primal{s}_h.csv")
        assert len(pr) == tr.h.sum()
        data.append(
            dict(
                seed=s,
                h=tr.h.sum(),
                z=tr.z.sum(),
                exclusive_h=((tr.h == 1) & (tr.z == 0)).sum(),
                exclusive_z=((tr.h == 0) & (tr.z == 1)).sum(),
                global_lower=pr["global"].max(),
                context_lower=pr.iloc[:, 1:].values.max(),
                global_upper=t.loc["global", "cover"],
                context_upper=t.loc["context", "cover"],
            )
        )
    df = pd.DataFrame(data)
    assert np.all(df.global_lower <= df.global_upper) and np.all(
        df.context_lower <= df.context_upper
    )
    export(df, "capacity")
    print(df.sum())
    means = pd.read_csv(O / "means.csv").set_index("method")
    fit = pd.read_csv(O / "fit_checks.csv")
    assert (
        fit[fit.method != "free"].drift.max() < 1e-5 and fit.max_local.max() < 0.25001
    )
    print(fit.groupby("method")[["context_norm", "initial", "final"]].mean())
    for s in seeds:
        assert np.array_equal(np.load(O / f"{s}_fit.npz")["names"], means.index[:13])
    fig, axs = plt.subplots(
        1,
        3,
        figsize=(11.7, 3.15),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.02, 1.36, 1.05]},
    )
    a, b, c = axs
    a.set_title("A    Robust conflict decisions")
    values = [
        df.h.sum(),
        df.context_upper.sum(),
        df.context_lower.sum(),
        int(means.loc["scene_context", "robust"] * 1024),
    ]
    a.barh(range(4), values, color=[blue, blue, green, orange], height=0.56)
    for i, v in enumerate(values):
        a.text(v + 6, i, str(v), weight="bold", va="center")
    a.set(
        yticks=range(4),
        yticklabels=["Individual", "Shared upper", "Shared lower", "Trained CPA"],
        xlabel="Seed–scenes out of 1,024",
        xlim=(0, 525),
    )
    a.invert_yaxis()
    m = ["B", "H", "ordinary", "old_global", "scene_global", "generic", "scene_context"]
    p = means.loc[m]
    y = np.arange(len(p))
    b.set_title("B    Fixed 32-action selection")
    b.grid(axis="x", color="#dfe8ef")
    b.scatter(100 * p.natural, y, color=blue, label="Natural")
    b.scatter(100 * p.paired, y, color=green, label="Paired")
    b.set(
        yticks=y,
        yticklabels=[
            "Frozen B",
            "H1",
            "Ordinary",
            "Old CPA",
            "Scene, global",
            "Generic",
            "Scene CPA",
        ],
        xlabel="Success (%)",
        xlim=(36, 49),
        ylim=(7.8, -0.5),
    )
    b.legend(ncol=2, loc="lower center", fontsize=8)
    f = pd.read_csv(O / "ablation.csv")
    t = (
        f[f.alt == "generic"]
        .groupby("tag")
        .sum()
        .loc[["natural", "paired", "conflict"]]
    )
    c.set_title("C    CPA versus generic ranker")
    for sign, k, col in [(1, "wins", green), (-1, "losses", orange)]:
        c.barh(range(3), sign * t[k], height=0.45, color=col)
        for i, v in enumerate(t[k]):
            if v:
                c.text(
                    sign * (v + 0.23),
                    i,
                    str(v),
                    ha="left" if sign == 1 else "right",
                    va="center",
                    weight="bold",
                    color=col,
                )
    c.axvline(0, color=ink, lw=0.7)
    c.set(
        yticks=range(3),
        yticklabels=["Natural", "Paired", "Conflict"],
        xlabel="Lost successes    |    Gained successes",
        xlim=(-5.2, 6.2),
        xticks=[-4, -2, 0, 2, 4, 6],
        xticklabels=[4, 2, 0, 2, 4, 6],
    )
    c.invert_yaxis()
    save(fig, "visual")


if __name__ == "__main__":
    plot()
