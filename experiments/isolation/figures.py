"""Rebuild figures from recorded outcomes without importing GPU modules."""

from pathlib import Path
from experiments.rank import figures as fig
from experiments.rank.figures import (
    plt,
    setup,
    save,
    line,
    ink,
    red,
    teal,
    gray,
    blue,
    point,
    np,
    pd,
)
from matplotlib.ticker import PercentFormatter

root = Path("docs/mh_peira/conditional")
E = root / "isolation/evidence"
fig.F = E.parent / "figures"
fig.F.mkdir(exist_ok=True)


def read(n):
    return pd.read_csv(E / (n + ".csv"))


def dots(a, samples, labels, colors):
    for j, (x, c) in enumerate(zip(samples, colors)):
        a.errorbar(j, x.mean(), yerr=x.sem(), fmt="o", capsize=4, color=c, ms=6)
    a.set_xticks(range(len(labels)), labels, fontsize=9)
    a.margins(0.12, 0.17)


def make():
    f, (a, b) = setup(
        [
            "A   Equal movement, different response",
            "B   Same choices, different cost signals",
        ]
    )
    d = read("interventions")
    for j, (m, c, t) in enumerate(
        [("full", gray, "Old 1 + 5"), ("single", blue, "Old 1"), ("quiet", teal, "New")]
    ):
        x = d[d.method == m].pivot(
            index="seed", columns="intervention", values="energy"
        )[["arm", "object", "background", "contact"]]
        a.bar(
            np.arange(4) + 0.24 * (j - 1),
            x.mean(),
            yerr=x.sem(),
            width=0.22,
            capsize=2,
            label=t,
            color=c,
        )
    a.set_xticks(range(4), ["Arm", "Object", "Noise", "Both"])
    a.set_ylabel("Projected energy / input energy")
    a.set_ylim(0, 1.22)
    a.legend(fontsize=8, loc="upper center", ncol=3)
    a.axhline(1, ls="--", lw=0.8, color=gray)
    z = read("logged").query("group=='all'")
    dots(
        b,
        [z[z.method == k].delta for k in ["prior", "quiet", "oracle"]]
        + [z[z.method == "prior"].physical],
        ["Old", "New", "True axes", "Physical"],
        [red, teal, blue, ink],
    )
    b.axhline(0, ls="--", color=gray, lw=0.9)
    b.set_ylabel("Cost change vs whole code  (lower better)")
    save(
        f,
        "01_isolation",
        "16 seeds · ±1 SE · A: length .50, 256 episodes per fold · B: fixed C10 overrides, 262,144 starts, paired simulator shocks · CPU",
    )
    f, (a, b) = setup(
        ["A   Arm leakage at two sample sizes", "B   When a repeatable target is wrong"]
    )
    d = read("scarce")
    for m, c, l in [
        ("full", gray, "Old 1 + 5"),
        ("single", blue, "Old 1"),
        ("quiet", teal, "New"),
    ]:
        line(
            a,
            d[d.method == m].pivot(index="seed", columns="n", values="arm").values,
            [0, 1],
            l,
            c,
        )
    a.set_xticks([0, 1], ["256", "1,024"])
    a.set_xlabel("Episodes per fold")
    a.set_yscale("log")
    a.set_ylabel("Arm energy fraction  (log scale)")
    a.axhline(0.1, color=gray, lw=0.8, ls="--")
    a.set_ylim(0.00008, 0.4)
    a.legend(fontsize=8, loc="upper center", ncol=3)
    cases = ["scarce", "background", "slow", "gain"]
    dat = [read(k).query("n==256 and method=='quiet'") for k in cases]
    for j, (m, c, l) in enumerate(
        [("rep", gray, "Replication"), ("obj", teal, "Object"), ("arm", red, "Arm")]
    ):
        b.bar(
            np.arange(4) + (j - 1) * 0.25,
            [v[m].mean() for v in dat],
            width=0.23,
            yerr=[v[m].sem() for v in dat],
            label=l,
            color=c,
            capsize=2,
        )
    b.set_ylim(0, 1.25)
    b.set_xticks(range(4), ["Base", "Slow noise", "2 switches", "Arm gain"], fontsize=9)
    b.legend(fontsize=8, ncol=3, loc="upper center")
    b.set_ylabel("Mean squared overlap")
    save(
        f,
        "02_stability",
        "16 seeds · ±1 SE · B: 256 episodes per fold, new estimator · changing arm gain redirects the estimated response · CPU",
    )
    f, (a, b) = setup(
        [
            "A   Profiled curvature at the arm solution",
            "B   Extra object readout from a single step",
        ]
    )
    for m, c, l in [
        ("H1", gray, "H1"),
        ("Hplus", blue, "H1 + term"),
        ("CPA", ink, "CPA"),
        ("Cplus", teal, "CPA + term"),
    ]:
        d = read("theory").query("model==@m and actuator>0")
        a.plot(d.actuator, d.K, "o-", ms=4, label=l, color=c)
    a.axhline(0, ls="--", color=gray, lw=0.9)
    a.set_xticks([0.18, 0.2, 0.22])
    a.set_xlabel("Object action coefficient")
    a.set_ylabel("Angular curvature")
    a.legend(fontsize=8, ncol=2)
    d = read("intervals").set_index("name")
    for i, k in enumerate(
        [
            "C10 new",
            "C10 oracle",
            "C10 old",
            "C10 random",
            "C10 new_equal",
            "prefix new",
        ]
    ):
        row = d.loc[k]
        c = red if row.hi < 0 else (teal if row.lo > 0 else gray)
        b.plot([row.lo * 1e5, row.hi * 1e5], [i, i], lw=2, color=c)
        b.plot(row["mean"] * 1e5, i, "o", color=c)
    b.set_yticks(
        range(6), ["New", "True axes", "Old", "Random", "Equal length", "Prefix"]
    )
    b.axvline(0, color=gray, ls="--", lw=0.9)
    b.invert_yaxis()
    b.set_xlabel("Object R² gain over CPA  (×10⁻⁵)")
    save(
        f,
        "03_update",
        "A: ideal two-mode example, direct Hessian · B: 16 archived seeds, pointwise paired 95% bootstrap intervals, C10 unless labeled · CPU",
    )
    f, (a, b) = setup(
        [
            "A   Archived acquisition at width three",
            "B   Earlier recovery at width four",
        ]
    )
    d = pd.read_csv(root / "rank/evidence/scarce_11200_dev_curves.csv")
    h = pd.read_csv(root / "selective/evidence/history.csv")
    for j, (k, c) in enumerate([("H1", gray), ("H10", blue), ("C10", teal)]):
        v = d[d.method == k].pivot(index="seed", columns="step", values="obj")
        line(a, v.values, v.columns, k, c)
        z = h[h.method == k].groupby("step").joint
        b.errorbar(
            z.mean().index,
            z.mean(),
            yerr=z.sem(),
            color=c,
            fmt="o",
            ms=11 - 3 * j,
            capsize=3,
            label=k,
        )
    a.axhline(0.7, ls="--", lw=0.9, color=gray)
    a.set_ylabel("Object R²")
    a.legend(ncol=3, fontsize=8)
    a.set_xlabel("Archived training update")
    b.set_xticks([0, 50, 150, 300, 450])
    b.set_xlabel("Continuation update")
    b.set_ylabel("Jointly readable donors")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_ylim(0, 1.12)
    b.axvspan(0, 50, color=blue, alpha=0.08)
    b.text(75, 0.59, "No observation between\nupdates 0 and 50", fontsize=9)
    b.legend(fontsize=8, loc="lower right")
    save(
        f,
        "04_history",
        "Historical only · A: 16 seeds · B: 68 donors, below joint threshold 61 / 0 / 0 / 0 / 0 · ±1 SE · no new encoder training",
    )
    f, (a, b) = setup(
        [
            "A   Predicted and observed cost by rank",
            "B   Contact error despite better likelihood",
        ]
    )
    z = read("archive/ranks").query("model=='C10' and method=='mix'")
    for k, c, l in [
        ("predicted", blue, "Forecast"),
        ("projected", teal, "Projected"),
        ("physical", red, "Physical"),
    ]:
        line(
            a,
            z.pivot(index="seed", columns="rank", values=k).values,
            np.arange(1, 33),
            l,
            c,
            None,
        )
    a.axhline(0, color=gray, ls="--", lw=0.8)
    a.legend(fontsize=8)
    a.set_xlabel("Mixture rank  (1 = preferred)")
    a.set_ylabel("Cost relative to bank mean")
    v = read("archive/forecast").query("model=='C10'")
    for j, (k, c, l) in enumerate(
        [
            ("point", gray, "Point"),
            ("gauss", blue, "Gaussian"),
            ("mix", teal, "Mixture"),
        ]
    ):
        vals = v[v["head"] == k][["free", "contact", "error"]]
        b.bar(
            np.arange(3) + (j - 1) * 0.25,
            vals.mean(),
            width=0.23,
            yerr=vals.sem(),
            capsize=3,
            color=c,
            label=l,
        )
    b.set_xticks(range(3), ["Free start", "Contact", "All"])
    b.set_ylabel("Mean displacement error")
    b.legend(fontsize=8)
    save(
        f,
        "05_prediction",
        "C10 · 16 seeds · ±1 SE · A: 96 balanced starts, 128 independent futures · B: 128 test episodes per seed · GPU 0 / CPU",
    )
    f, (a, b) = setup(
        ["A   Where planning quality is lost", "B   Matched changes in physical regret"]
    )
    z = read("archive/policy").query("panel=='balanced' and model=='C10'")
    point(
        a,
        z,
        "regret",
        ["whole", "physical_ref", "target_ref", "latent_ref", "mix", "short"],
        [gray, ink, teal, blue, red, teal],
        ["Whole", "Phys.*", "Filter*", "Code*", "Mix", "Top 4"],
    )
    a.set_ylabel("Physical regret  (lower better)")
    a.tick_params(axis="x", labelsize=8)
    z = read("paired").set_index("contrast")
    for j, k in enumerate(
        [
            "balanced regret",
            "natural regret",
            "balanced vs H10",
            "balanced interaction",
            "balanced vs H1",
        ]
    ):
        v = z.loc[k]
        b.plot([v.family_lo, v.family_hi], [j, j], lw=2, color=blue)
        b.plot(v["mean"], j, "o", color=blue)
    b.set_yticks(
        range(5), ["Balanced", "Natural", "vs H10", "Interaction", "vs H1 whole"]
    )
    b.invert_yaxis()
    b.axvline(0, ls="--", color=gray, lw=0.8)
    b.set_xlabel("C10 top four minus reference")
    save(
        f,
        "06_decision",
        "16 seeds × 96 starts · A: ±1 SE, *privileged futures · B: simultaneous 95% intervals across 14 contrasts · GPU 0 / CPU",
    )
    f, axes = setup(["A   New success", "B   Lost success"], (10.5, 4.6))
    z = read("paths")
    for a, flag in zip(axes, [True, False]):
        v = z[z.win == flag]
        g = v.iloc[0]
        for k, c, l in [("whole", gray, "Whole"), ("short", teal, "Top four")]:
            s = v[v.method == k]
            a.plot(s.armx, s.army, "--.", color=c, lw=1)
            a.plot(
                s.objx,
                s.objy,
                "-o",
                ms=3,
                color=c,
                label=f"{l} {s.distance.iloc[0]:.2f}",
            )
        a.add_patch(plt.Circle((g.gx, g.gy), 0.2, color=blue, alpha=0.12))
        a.scatter(g.gx, g.gy, s=100, marker="*", color=ink)
        a.scatter(g.objx, g.objy, color=ink, s=24, zorder=5)
        a.set_aspect("equal", adjustable="datalim")
        a.margins(0.2)
        a.set_xlabel(f"x position · seed {g.seed}, task {g.task}")
        a.set_ylabel("y position")
        a.legend(fontsize=8, loc="best")
    save(
        f,
        "07_paths",
        "First discordant C10 contact example per sign · solid object, dashed arm · dot start, star goal · final distances in legend · CPU replay",
    )


if __name__ == "__main__":
    make()
