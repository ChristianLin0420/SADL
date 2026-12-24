"""Figures from frozen measurements only. PNG and vector PDF share one source."""

import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pathlib import Path

E = Path("docs/mh_peira/conditional/budget/evidence")
F = E.parent / "figures"
F.mkdir(exist_ok=True)
ink = "#132e46"
teal = "#00786d"
red = "#b34421"
gold = "#be8210"
blue = "#3664af"
gray = "#64778a"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#bdcbd3",
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
    }
)


def read(n):
    return pd.read_csv(E / (n + ".csv"))


def pair(title, labels):
    global fig
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.2))
    fig.subplots_adjust(left=0.092, right=0.974, bottom=0.19, top=0.74, wspace=0.44)
    fig.text(0.035, 0.89, title, fontsize=15, fontweight="bold")
    for a, l in zip(ax, labels):
        a.set_title(l, loc="left", fontsize=11, pad=11)
        a.grid(axis="y", color="#e4ebef")
        a.tick_params(length=0, pad=6, labelsize=9)
    return ax


def save(name, note):
    fig.text(0.036, 0.026, note, fontsize=9, color=gray)
    for ext in ["png", "pdf"]:
        fig.savefig(
            F / (name + "." + ext), dpi=175, bbox_inches="tight", pad_inches=0.12
        )
    plt.close(fig)


def bars(a, k, v, names, colors, digits=1):
    y = np.arange(len(k))
    a.grid(False)
    a.barh(y, v, color=colors, height=0.55)
    a.set_yticks(y, names)
    a.set_xlim(0, max(v) * 1.25)
    a.invert_yaxis()
    for i, x in enumerate(v):
        a.text(x + max(v) * 0.02, i, f"{x:.{digits}f}", va="center", fontsize=9)


def run():
    h = read("replay").groupby("removed").mean()
    g = read("geometry_means").query('method=="budget"').set_index("case")
    a, b = pair(
        "01    Protecting two directions left little arm subtraction",
        [
            "Arm subtraction by directions protected (%)",
            "Object and arm overlap of the frozen proxy",
        ],
    )
    a.plot(h.index, h.arm * 100, "o-", color=teal)
    a.set_xticks(h.index)
    for i in (0, 1, 2, 6):
        a.annotate(
            f"{h.arm[i]*100:.2f}",
            (i, h.arm[i] * 100),
            xytext=(3, 8),
            textcoords="offset points",
            size=9,
        )
    a.set_ylim(-5, 93)
    cases = ["scarce", "slow", "matched", "always", "none", "gain"]
    y = np.arange(6)
    b.barh(y - 0.15, g.loc[cases].proxy_object, 0.3, color=teal, label="Object")
    b.barh(y + 0.15, g.loc[cases].proxy_arm, 0.3, color=red, label="Arm")
    b.set_yticks(
        y, ["Sparse", "2nd actuator", "Matched noise", "Always", "Never", "Arm gain"]
    )
    b.invert_yaxis()
    b.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.24), fontsize=9)
    save(
        "01_identity",
        "16 seeds per condition. Overlap measures squared subspace alignment. Residual overlap can lie outside both physical spans.",
    )
    a, b = pair(
        "02    The optimum on the fit episodes loses protection on new episodes",
        ["Equal state and effect budgets (%)", "Audit energy removed (%)"],
    )
    grid = read("grid")
    x = grid[grid.p == grid.q].groupby("p").mean()
    x = x[x.index <= 0.4]
    for metric, n, c in [
        ("fit", "Fit energy removed", ink),
        ("state", "Audit state leakage", blue),
        ("effect", "Audit effect leakage", red),
    ]:
        a.plot(x.index * 100, x[metric] * 100, "o-", ms=4, label=n, color=c)
    a.plot([0, 40], [0, 40], "--", lw=1, color=gray)
    a.legend(fontsize=8.5)
    tr = read("transfer_means").set_index("method")
    k = ["raw", "scalar", "rescaled", "shorted", "primary"]
    bars(
        b,
        k,
        tr.loc[k].energy.values * 100,
        ["Raw 10%", "Scalar 10%", "Rescaled", "Low rank", "Selected"],
        [red, teal, gray, gray, blue],
        2,
    )
    b.axvline(15, ls="--", c=ink, lw=1)
    save(
        "02_frontier",
        "Left dashed line is the nominal leakage cap. Right dashed line marks the 15% removal target. Raw 10% violated the cap on all 16 seeds.",
    )
    a, b = pair(
        "03    Selection most often turned conditioning off",
        ["Selected eigenvalues by seed", "Cosine with the H1 gradient"],
    )
    mat = np.linalg.eigvalsh(np.load(E / "contractions.npz")["M"])[:, ::-1]
    im = a.imshow(
        mat, aspect="auto", vmin=0, vmax=1, cmap="GnBu", interpolation="nearest"
    )
    a.grid(False)
    a.set_yticks(range(0, 16, 3), [str(11200 + i) for i in range(0, 16, 3)])
    a.set_xticks([0, 4, 9, 14, 19], [1, 5, 10, 15, 20])
    fig.colorbar(im, ax=a, pad=0.025)
    angle = read("angles")
    for i, (k, c) in enumerate(
        zip(["ordinary", "scalar", "budget", "hard"], [gray, teal, blue, red])
    ):
        v = angle[angle.method == k].cos.to_numpy()
        b.scatter(np.linspace(-0.13, 0.13, len(v)) + i, v, c=c, s=17, alpha=0.55)
        b.hlines(v.mean(), i - 0.24, i + 0.24, color=ink, lw=2)
    b.set_xticks(range(4), ["Ordinary", "Scalar", "Selected", "Hard"])
    save(
        "03_modes",
        "Eigenvalues in descending order. Black bars mark mean gradient cosine across the same 16 archived checkpoints.",
    )
    a, b = pair(
        "04    Nine proposals passed both local acceptance tests",
        [
            "Object readout gain vs dense (× 1,000)",
            "Response risk reduction vs dense (× 1,000,000)",
        ],
    )
    z = read("steps")
    z = z.pivot(index="seed", columns="method", values=["obj", "effect", "chosen"])
    for ax, k, scale in [(a, "obj", 1e3), (b, "effect", 1e6)]:
        c = z["chosen"]["program"].astype(bool)
        v = (z[k]["program"] - z[k]["dense"]).astype(float) * scale
        ax.axhline(0, color=gray, lw=1)
        for sel, col, t in [(True, teal, "Accepted"), (False, red, "Fallback")]:
            ax.scatter(
                v.index[c == sel] - 11200, v[c == sel], s=36, c=col, label=t, zorder=4
            )
        ax.set_xticks([0, 3, 6, 9, 12, 15])
        ax.set_xlabel("Seed minus 11200", fontsize=9)
    a.legend(fontsize=8.5)
    save(
        "04_updates",
        "Gains are measured on audit episodes. Rejected steps revert to the dense baseline. This is a one-update experiment.",
    )
    a, b = pair(
        "05    The signed control retained its advantage at later commands",
        ["Mean squared increment error", "Contact average precision (%)"],
    )
    hz = read("horizon_means").query("model=='C10'")
    for k, c in [
        ("signed", teal),
        ("residual", gray),
        ("sampled", gold),
        ("paired", blue),
    ]:
        v = hz[hz.method == k]
        a.plot(v.horizon, v.increment, "o-", ms=4, color=c, label=k.capitalize())
        b.plot(v.horizon, v.ap * 100, "o-", ms=4, color=c)
    b.plot(v.horizon, v.rate * 100, "--", color=ink, lw=1.1, label="Prevalence")
    for ax in (a, b):
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Command position", fontsize=9)
    a.legend(fontsize=8, loc="upper left", ncol=2)
    b.legend(fontsize=8, loc="best")
    save(
        "05_effects",
        "Archived CPA codes. The model predicts each response coefficient before seeing the corresponding command. Contact labels are audit-only.",
    )
    a, b = pair(
        "06    Goal sensitivity improved over the previous cost head",
        [
            "Same choice for opposite goals (%)",
            "Centered contrast cosine with reference",
        ],
    )
    d = (
        read("diagnostics_means")
        .query('panel=="balanced" and model=="C10"')
        .set_index("method")
    )
    k = ["joint", "direct", "signed", "residual", "separate", "paired"]
    labels = ["Old cost", "Direct", "Signed", "Residual", "Separate", "Paired"]
    colors = [red, gray, teal, gray, gray, blue]
    bars(a, k, d.loc[k].same_goal_choice.values * 100, labels, colors)
    bars(b, k, d.loc[k].mirror_cos.values, labels, colors, 3)
    save(
        "06_goals",
        "A low repeat rate alone is insufficient. The signed endpoint control still aligned best with goal-dependent physical costs.",
    )
    a, b = pair(
        "07    More hits came with extra movement and higher average regret",
        ["Regret vs arm travel (lower is better)", "Success by policy (%)"],
    )
    p = (
        read("policy_means")
        .query('panel=="balanced" and model=="C10"')
        .set_index("method")
    )
    k = ["whole", "short", "movement", "signed_cost", "signed", "direct", "paired"]
    l = ["Whole", "Top four", "Motion cap", "Old cost", "Signed", "Direct", "Paired"]
    colors = [ink, teal, gold, red, teal, gray, blue]
    a.axvspan(0, p.loc["whole"].movement + 0.02, color="#dbf1ea")
    for key, name, c, (xx, yy) in zip(
        k,
        l,
        colors,
        [(-15, 17), (10, -4), (13, 7), (5, 4), (6, 6), (-37, 7), (-19, -14)],
    ):
        v = p.loc[key]
        a.scatter(v.movement, v.regret, c=c, s=42)
        a.annotate(
            name,
            (v.movement, v.regret),
            xytext=(xx, yy),
            textcoords="offset points",
            fontsize=8.5,
        )
    a.set_xlim(0.23, 1.10)
    a.set_ylim(0.232, 0.355)
    a.set_xlabel("Mean physical arm travel", fontsize=9)
    bars(b, k, p.loc[k].success.values * 100, l, colors, 2)
    save(
        "07_policy",
        "Balanced tasks. The green band allows up to .02 extra travel over whole-code selection. The motion cap uses a learned proxy.",
    )
    a, b = pair(
        "08    The paired forecast did not establish a CPA-specific gain",
        ["Regret reduction on frozen CPA codes", "CPA gain minus matched H1 gain"],
    )
    r = read("intervals").set_index("name")
    for ax, pre in [(a, ""), (b, "C-H ")]:
        ax.axvline(0, c=gray, ls="--", lw=1)
        for j, key in enumerate(
            ["signed_cost", "signed", "direct", "residual", "separate", "whole"]
        ):
            t = r.loc[pre + "regret gain over " + key]
            c = teal if t.all_lo > 0 else red if t.all_hi < 0 else blue
            ax.hlines(j, t.all_lo, t.all_hi, color=c, lw=2)
            ax.scatter(t["mean"], j, c=c, s=42)
        ax.set_yticks(
            range(6), ["Old cost", "Signed", "Direct", "Residual", "Separate", "Whole"]
        )
        ax.invert_yaxis()
        ax.set_xlabel("Positive favors paired supervision", fontsize=9)
    save(
        "08_attribution",
        "Paired seed estimates and simultaneous 95% intervals across 111 comparisons. These contrasts use archived encoders.",
    )

    a, b = pair(
        "09    Extra successes did not offset larger errors on shared misses",
        [
            "Changed outcomes on 1,536 balanced tasks",
            "Contribution to mean regret reduction",
        ],
    )
    data = read("outcomes").query("model=='C10' and panel=='balanced'")
    for j, (k, c, name) in enumerate(
        [
            ("whole", ink, "Whole code"),
            ("signed", teal, "Signed"),
            ("residual", blue, "Residual"),
        ]
    ):
        m = data[data.control == k].groupby("group")
        n = m["count"].sum()
        y = m["gain"].mean()
        a.barh(j, n["won"], color=c, height=0.48)
        a.barh(j, -n["lost"], color=c, height=0.48, alpha=0.42)
        a.text(n["won"] + 1, j, str(n["won"]), va="center", size=9)
        a.text(-n["lost"] - 1, j, str(n["lost"]), ha="right", va="center", size=9)
        b.barh(
            np.arange(4) + (j - 1) * 0.22,
            y[["won", "lost", "neither", "all"]].values,
            height=0.21,
            color=c,
            label=name,
        )
    a.set_yticks(range(3), ["Whole code", "Signed", "Residual"])
    a.set_xlim(-46, 58)
    a.set_xlabel("Lost hits                    Gained hits", fontsize=9)
    b.set_yticks(range(4), ["Gained hit", "Lost hit", "Both missed", "All tasks"])
    for ax in (a, b):
        ax.invert_yaxis()
        ax.axvline(0, lw=1, color=gray)
        ax.grid(False)
    b.legend(fontsize=8, loc="upper left")
    save(
        "09_switches",
        "Paired predictor versus each comparator. Positive values favor paired. All tasks include shared hits, whose contribution was below .00003.",
    )


if __name__ == "__main__":
    run()
