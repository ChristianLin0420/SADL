"""Rebuild review figures with the archived seed and task tables."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from .analysis import O, P, C, draws

OUT = O / "figures"
OUT.mkdir(exist_ok=True)
blue, green, orange, ink, muted = "#215D9A", "#007667", "#A55420", "#182E43", "#506376"
colors = dict(A=ink, E=blue, H=blue, M=orange, S=orange, L=green, D=muted)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#B7C4CF",
        "ytick.color": muted,
        "xtick.color": muted,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "svg.fonttype": "none",
        "svg.hashsalt": "cross17",
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
    }
)


def read(k, base=O):
    return pd.read_csv(base / (k + ".csv"))


def frame(n, title, sub, rows=2, cols=3):
    f, axs = plt.subplots(
        rows, cols, figsize=(14, 8.6 if rows == 2 else 6.1), squeeze=False
    )
    f.subplots_adjust(
        top=0.762 if rows == 2 else 0.705,
        bottom=0.162 if rows == 2 else 0.21,
        left=0.078,
        right=0.969,
        hspace=0.67,
        wspace=0.39,
    )
    f.text(
        0.037,
        0.94,
        "OBJECT INFORMATION     /     "
        + str(n).zfill(2)
        + "     •     RETROSPECTIVE ANALYSIS",
        weight="bold",
        fontsize=9,
        color=green,
    )
    f.text(0.035, 0.88 if rows == 2 else 0.866, title, fontsize=19, weight="bold")
    f.text(0.036, 0.832 if rows == 2 else 0.802, sub, color=muted, fontsize=10.8)
    return f, axs.ravel()


def finish(f, fn, note, base):
    f.text(0.036, 0.066, note, color=muted, fontsize=9.3)
    f.text(0.036, 0.027, base, fontsize=9, weight="bold", color=ink)
    for ext in ["png", "svg"]:
        dest = OUT / (fn + "." + ext)
        f.savefig(dest, dpi=155, metadata={"Date": None} if ext == "svg" else None)
        if ext == "svg":
            dest.write_text(
                "\n".join(l.rstrip() for l in dest.read_text().splitlines()) + "\n"
            )
    plt.close(f)


def panel(a, title, x="", y=""):
    a.set_title(title, loc="left", weight="bold", fontsize=12, pad=8)
    a.set(xlabel=x, ylabel=y)
    a.grid(axis="y", color="#E3E9EE", lw=0.7)
    a.xaxis.set_major_locator(MaxNLocator(5))


def zero(a, x=False):
    (a.axvline if x else a.axhline)(0, lw=1, c=muted, ls="--", zorder=0)


def series(a, t, x, y, labels, title, unit, ylabel, threshold=None, cut=False):
    panel(a, title, unit, ylabel)
    if threshold is not None:
        a.axhline(threshold, c=muted, lw=1, ls=":")
    if cut:
        a.axvline(50, c=muted, ls="--", lw=0.9)
    ends = []
    for j, label in labels.items():
        v = t[t.arm == j].pivot(index="seed", columns=x, values=y)
        grid = v.columns.to_numpy()
        b = v.values[draws(len(v))].mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        mu = v.mean().values
        a.fill_between(grid, lo, hi, color=colors[j], alpha=0.11, lw=0)
        a.plot(grid, mu, color=colors[j], ls="--" if j in ("M", "L") else "-", lw=1.8)
        a.scatter(grid[-1], mu[-1], s=16, marker="s", color=colors[j])
        ends.append((mu[-1], label, j))
    low, high = a.get_ylim()
    gap = (high - low) * 0.101
    adj = []
    for v, n, j in sorted(ends):
        adj.append(max(v, adj[-1] + gap if adj else low))
    if adj[-1] > high:
        adj = np.asarray(adj) - (adj[-1] - high)
    span = grid[-1] - grid[0]
    for (v, n, j), target in zip(sorted(ends), adj):
        a.annotate(
            n,
            (grid[-1], v),
            (grid[-1] + 0.055 * span, target),
            va="center",
            fontsize=9,
            color=colors[j],
            weight="bold",
            arrowprops=dict(arrowstyle="-", lw=0.6, color=colors[j]),
        )
    a.set_xlim(grid[0], grid[-1] + 0.36 * span)
    a.set_xticks(np.linspace(grid[0], grid[-1], 5))


def histories():
    f, ax = frame(
        1,
        "Three different failure histories",
        "Validation readouts for selected synthetic donors and PushT. Cube uses the held-out test replay. Dashed vertical lines mark the Cube fork.",
    )
    s = read("synthetic_curves")
    p = read("curves", P)
    c = read("curves", C).query("split=='test'")
    for i, (k, label) in enumerate(
        [("object_r2", "Synthetic  /  Object"), ("arm_r2", "Synthetic  /  Arm")]
    ):
        series(
            ax[3 * i],
            s,
            "step",
            k,
            {"A": "SVReg", "H": "H1", "M": "MH"},
            label,
            "Continuation updates",
            "R²",
            0.7 if not i else None,
        )
    for i, (k, label) in enumerate(
        [("agent", "PushT  /  Pusher"), ("block", "PushT  /  Block")]
    ):
        series(
            ax[3 * i + 1],
            p,
            "pct",
            k,
            {"A": "SVReg", "E": "Early"},
            label,
            "Training (%)",
            "R²",
            0.7,
        )
    for i, (k, label) in enumerate(
        [("Z_height", "Cube  /  Height"), ("Z_arm", "Cube  /  Gripper")]
    ):
        series(
            ax[3 * i + 2],
            c,
            "pct",
            k,
            {"A": "SVReg", "E": "Early", "L": "Late", "S": "Slow"},
            label,
            "Training (%)",
            "R²",
            0.7 if not i else None,
            True,
        )
    finish(
        f,
        "01_histories",
        "Lines show means with 95% seed bootstrap bands. Dotted guides mark 0.70 where shown. The H1 and MH synthetic traces nearly coincide. Late shares the SVReg prefix.",
        "68 selected donors at k = 4   /   10 PushT and 12 Cube seeds   /   Visual models at 192 dimensions, H1 weight .003, NVIDIA L20Y",
    )


def spectral():
    f, ax = frame(
        2,
        "A weak synthetic direction returns under both PEIRA variants",
        "Test cross-moments at four temporal lags. Each point summarizes the same 68 donors. The right panel shows an eigenvalue ratio computed within each seed.",
        1,
    )
    s = read("lagged_spectra")
    s["ratio"] = s.eig1 / s.eig4
    for a, k, label, unit in zip(
        ax,
        ["eig1", "alignment", "ratio"],
        ["Smallest eigenvalue", "Moment alignment", "Smallest / largest"],
        ["Cross-moment units", "Mean cosine", "Eigenvalue ratio"],
    ):
        panel(a, label, "Lag (steps)", unit)
        for i, (j, n) in enumerate(zip("DAHM", ["Donor", "SVReg", "H1", "MH"])):
            v = s[s.arm == j].pivot(index="seed", columns="h", values=k).values
            q = np.percentile(v[draws(68)].mean(1), [2.5, 97.5], axis=0)
            mu = v.mean(0)
            grid = np.arange(4) + (i - 1.5) * 0.068
            a.errorbar(
                grid,
                mu,
                yerr=np.abs(q - mu),
                color=colors[j],
                marker=["s", "o", "D", "^"][i],
                ls="--" if j in "DM" else "-",
                capsize=3,
                lw=1.5,
                ms=5,
                label=n,
            )
        a.set_xticks(range(4), [1, 2, 4, 8])
        a.set_xlim(-0.3, 3.3)
    ax[0].legend(frameon=False, fontsize=9, ncol=2)
    finish(
        f,
        "02_synthetic_spectrum",
        "Means and 95% seed intervals. Offsets separate overlapping estimates. The smallest eigenvalue measures a spectral direction without assigning semantic identity.",
        "Synthetic   /   68 selected donors   /   17 frames, k = 4, 2,000 continuation steps   /   uncentered symmetrized cross-moments",
    )


def forest(a, vals, labels, keys, title, x, lim=None):
    panel(a, title, x)
    zero(a, True)
    for i, ((mu, lo, hi), j) in enumerate(zip(vals, keys)):
        a.hlines(i, lo, hi, color=colors[j], lw=2)
        a.scatter(mu, i, s=41, color=colors[j], zorder=3, edgecolor="white", lw=0.6)
    a.set_yticks(range(len(labels)), labels, fontsize=9)
    a.set_ylim(len(labels) - 0.5, -0.5)
    if lim:
        a.set_xlim(lim)


def indicators():
    r = read("correlations")
    v = read("trajectory_summary")
    f, ax = frame(
        3,
        "Negative H1 energy ranks models differently across methods",
        "Spearman correlations with the vulnerable factor. A positive coefficient means lower energy coincides with better projected readout.",
    )
    for i, (study, target, raw, arms, labels) in enumerate(
        [
            ("PushT", "Z_agent", "agent", "AEML", ["SVReg", "Early", "Lag 1", "Lag 2"]),
            (
                "Cube",
                "Z_height",
                "Z_height",
                "AELS",
                ["SVReg", "Early", "Late", "Slow"],
            ),
        ]
    ):
        t = r[
            (r.study == study) & (r.target == target) & (r.signal == "neg_energy")
        ].set_index("key")
        w = v[
            (v.study == study)
            & (v.target == raw)
            & (v.signal == "neg_energy")
            & (v.part == "entire")
        ]
        for j, (data, title) in enumerate(
            [
                (w[w["transform"] == "levels"].set_index("arm"), "Training levels"),
                (w[w["transform"] == "changes"].set_index("arm"), "Successive changes"),
                (t, "Final models"),
            ]
        ):
            z = data.loc[list(arms), ["spearman", "spearman_lo", "spearman_hi"]].values
            forest(
                ax[3 * i + j],
                z,
                labels,
                arms,
                study + "  /  " + title,
                "Spearman ρ",
                (-1.03, 1.03),
            )
    finish(
        f,
        "03_energy",
        "Left and middle show the median within-run correlation. Right shows the correlation across endpoints within each method. Intervals resample training seeds.",
        "10 PushT seeds × 21 snapshots on validation   /   12 Cube seeds × 23 snapshots on test   /   Direct H1, ridge .1   /   95% intervals",
    )
    f, ax = frame(
        4,
        "Capacity gains and geometry can move in opposite directions",
        "Spearman correlations of paired endpoint changes relative to SVReg. Route gain is the decrease in displacement error. Planning is task success.",
    )
    cmap = LinearSegmentedColormap.from_list(
        "changes", ["#914020", "#f7f8f8", "#156975"]
    )
    for i, (st, key, title, measures, labels) in enumerate(
        [
            (
                "PushT",
                "EA",
                "PushT   /   Early",
                ["Z_agent", "gain_Z_agent_error", "Z_rho_full", "cem_all"],
                ["Pusher", "Route", "Joint ρ", "All CEM"],
            ),
            (
                "Cube",
                "EA",
                "Cube   /   Early",
                ["Z_beyond_arm", "gain_Z_cube_error", "Z_rho", "cem_movement"],
                ["Added", "Route", "Joint ρ", "Move"],
            ),
            (
                "Cube",
                "LA",
                "Cube   /   Late",
                ["Z_beyond_arm", "gain_Z_cube_error", "Z_rho", "cem_movement"],
                ["Added", "Route", "Joint ρ", "Move"],
            ),
        ]
    ):
        a = ax[i]
        dat = (
            r[(r.study == st) & (r.key == key)]
            .pivot(index="signal", columns="target", values="spearman")
            .loc[["neg_energy", "Z_rank", "excitation", "transmission"], measures]
            .to_numpy()
        )
        a.set_title(title, loc="left", weight="bold", pad=11)
        a.imshow(dat, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        a.set_xticks(range(4), labels, fontsize=9)
        a.set_yticks(
            range(4),
            ["−Energy", "Rank", "Excitation", "Transfer"] if not i else [],
            fontsize=9,
        )
        for u in range(4):
            for w in range(4):
                val = dat[u, w]
                a.text(
                    w,
                    u,
                    f"{val:+.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(val) > 0.63 else ink,
                    fontsize=11,
                    weight="bold",
                )
    for a in ax[3:]:
        a.remove()
    f.subplots_adjust(left=0.098, top=0.742, bottom=-0.556)
    f.set_size_inches(14, 6.8)
    f.text(
        0.036,
        0.162,
        "Green = positive    /    Rust = negative    /    Added = residual height fraction beyond time and arm    /    Transfer = transmission",
        fontsize=10,
        color=muted,
    )
    finish(
        f,
        "04_paired",
        "One exploratory coefficient per cell. Uncertainty and ties are tabulated in correlations.csv. Use these for hypotheses, not checkpoint selection.",
        "10 PushT pairs   /   12 Cube pairs   /   common starts for CEM, 50 PushT goals and 35 movement-required Cube goals",
    )


def timing():
    f, ax = frame(
        5,
        "The common lift schedule hides a change in what is learned",
        "Projected height on 950 held-out Cube trajectories. Points in the lower row are paired endpoint differences from SVReg, one per seed.",
    )
    c = read("curves", C).query("split=='test'")
    for a, k, n, u in zip(
        ax,
        ["Z_height", "Z_residual", "Z_beyond_arm"],
        ["All phases", "Within the same time bin", "Added over arm and timing"],
        ["Height R²", "Fraction of residual variance", "Additional residual fraction"],
    ):
        series(
            a,
            c,
            "pct",
            k,
            {"A": "SVReg", "E": "Early", "L": "Late", "S": "Slow"},
            n,
            "Training (%)",
            u,
            cut=True,
        )
    t = read("joint_signs")
    for a, k, n in zip(ax[3:], "ELS", ["Early H1", "Late H1", "Slow SVReg"]):
        v = t[(t.study == "Cube") & (t.key == k + "A")]
        count = ((v.raw > 0) & (v.residual > 0)).sum()
        panel(
            a,
            n + f"   /   both up in {count}",
            "Δ raw height R²",
            "Δ residual fraction",
        )
        zero(a)
        zero(a, True)
        a.scatter(v.raw, v.residual, s=42, color=colors[k], edgecolor="white", lw=0.5)
        a.scatter(
            v.raw.mean(),
            v.residual.mean(),
            s=70,
            color=ink,
            marker="D",
            edgecolor="white",
        )
        a.set(xlim=(-0.44, 0.64), ylim=(-0.57, 0.38))
    finish(
        f,
        "05_clock",
        "Dashed vertical marks the midpoint. Clock alone explains 96.91% of total variance. Only 3.09% remains for the two residual panels. Diamonds show mean effects.",
        "Cube   /   12 paired seeds, 95% bootstrap bands   /   64 frames per episode   /   probe-fit time-bin means   /   projection ridge 1",
    )


def scatter():
    f, ax = frame(
        6,
        "The tradeoff appears within individual seed pairs",
        "Each circle shows a matched change versus SVReg. The upper right quadrant improves both measures. Diamonds mark the means.",
    )
    t = read("joint_signs")
    for i, (st, key, n, body, other) in enumerate(
        [
            ("PushT", "EA", "PushT  /  Early", "Pusher", "Block"),
            ("Cube", "EA", "Cube  /  Early", "Cube", "Gripper"),
            ("Cube", "LA", "Cube  /  Late", "Cube", "Gripper"),
        ]
    ):
        v = t[(t.study == st) & (t.key == key)]
        for j, (x, y, title, xlab, ylab) in enumerate(
            [
                (
                    "first_gain",
                    "second_gain",
                    f"{n}  ·  {v.both_improve.sum()}/{len(v)} both",
                    body + " error reduction",
                    other + " error reduction",
                ),
                (
                    "rank_delta",
                    "distance_delta",
                    n,
                    "Δ effective rank",
                    "Δ joint-distance ρ",
                ),
            ]
        ):
            a = ax[3 * j + i]
            panel(a, title, xlab, ylab)
            zero(a)
            zero(a, True)
            a.scatter(v[x], v[y], s=46, color=colors[key[0]], edgecolor="white", lw=0.7)
            a.scatter(
                v[x].mean(), v[y].mean(), s=75, marker="D", c=ink, edgecolor="white"
            )
            a.margins(0.15)
    finish(
        f,
        "06_tradeoff",
        "Independent routes move one body at a time. Positive gain means smaller normalized error. Lower panels contrast effective rank with distance fidelity. Axis ranges vary.",
        "PushT   /   10 pairs      Cube   /   12 pairs      24 routes per factor and 41 poses per route   /   projected features",
    )


def robustness():
    f, ax = frame(
        7,
        "How much do probe choice and outliers change the result?",
        "Final Cube height differences versus the paired SVReg model. Weak and strong refer to the ridge penalty, fixed before evaluation.",
    )
    d = read("effects")
    d = d[d.study == "Cube"]
    f.subplots_adjust(left=0.103, wspace=0.55)
    for i, (j, n) in enumerate(zip("ELS", ["Early", "Late", "Slow"])):
        v = d[d.key == j + "A"].set_index("metric")
        names = [
            "Z_weak",
            "Z_height",
            "Z_strong",
            "H_height",
            "Z_rbf_height",
            "H_rbf_height",
        ]
        forest(
            ax[i],
            v.loc[names, ["mean", "lo", "hi"]].to_numpy(),
            ["Z · .001", "Z · 1", "Z · 100", "CLS · 1", "Z · RBF", "CLS · RBF"],
            j * 6,
            n + "  /  decoder",
            "Δ height R²",
            (-0.33, 0.46),
        )
        names = [
            "Z_height",
            "Z_residual",
            "Z_beyond_arm",
            "gain_Z_cube_error",
            "gain_Z_arm_error",
            "Z_rho",
        ]
        a = ax[i + 3]
        forest(
            a,
            v.loc[names, ["mean", "loo_low", "loo_high"]].to_numpy(),
            ["Height", "Residual", "Added", "Cube gain", "Arm gain", "Joint ρ"],
            j * 6,
            n + "  /  omit one seed",
            "Δ score or error reduction",
        )
    finish(
        f,
        "07_sensitivity",
        "Upper intervals are paired 95% bootstrap estimates. Lower bars span the 12 leave-one-out means. The full sample is the dot. RBF uses 512 centers.",
        "Cube   /   12 paired seeds   /   Z = projected representation, CLS = encoder   /   route gains use normalized displacement error",
    )


def stories():
    f, ax = frame(
        8,
        "Three delayed acquisitions and three losses",
        "All qualifying Cube cases at projected height R² ≥ 0.70 for two consecutive measurements. Each comparison follows one seed.",
    )
    c = read("curves", C).query("split=='test'")
    for i, (a, s, j) in enumerate(
        zip(ax, [4300, 4305, 4308, 4300, 4303, 4309], "LLLEEE")
    ):
        v = c[c.seed == s]
        panel(
            a,
            ("Late" if j == "L" else "Early") + f"  /  {s}",
            "Training (%)",
            "Projected R²",
        )
        a.axvline(50, lw=1, color=muted, ls="--")
        a.axhline(0.7, lw=1, color=muted, ls=":")
        for k, m, col, ls, name in [
            ("A", "Z_height", ink, "-", "SVReg"),
            (j, "Z_height", colors[j], "-", "Height"),
            (j, "Z_arm", colors[j], "--", "Gripper"),
        ]:
            q = v[v.arm == k].sort_values("pct")
            a.plot(
                q.pct,
                q[m],
                color=col,
                ls=ls,
                lw=1.8 if m == "Z_height" else 1.1,
                label=name,
            )
        a.set(xlim=(0, 100), ylim=(0, 1.06), xticks=range(0, 101, 25))
        if i in (0, 3):
            a.legend(
                fontsize=8,
                ncol=3,
                loc="lower center",
                frameon=False,
                columnspacing=1,
                handlelength=1.4,
            )
    finish(
        f,
        "08_cases",
        "Solid colored curves show height. Dashed curves show gripper readout. Black curves show SVReg height. Late H1 starts from SVReg, including for seed 4300.",
        "Cube   /   test replay with 23 snapshots   /   individual cases, no averaging   /   midpoint at update 2,531",
    )


def plans():
    f, ax = frame(
        9,
        "Planning gains remain uncertain across both tasks",
        "Planning was measured only at final checkpoints. The lower panels relate negative H1 energy to success within matched seed differences.",
    )
    f.subplots_adjust(left=0.104, wspace=0.57)
    p = read("planning")
    for i, (st, section, arms, n) in enumerate(
        [
            ("PushT", "all", "E", "PushT  /  50 goals"),
            ("Cube", "movement", "ELS", "Cube  /  35 movement goals"),
            ("Cube", "lift", "ELS", "Cube  /  18 lift goals"),
        ]
    ):
        keys = ["EA", "MA", "LA"] if i == 0 else ["EA", "LA", "SA"]
        labels = ["Early", "Lag 1", "Lag 2"] if i == 0 else ["Early", "Late", "Slow"]
        q = p[(p.study == st) & (p.group == section)].set_index("key").loc[keys]
        forest(
            ax[i],
            q[["success", "crossed_lo", "crossed_hi"]].values * 100,
            labels,
            [k[0] for k in keys],
            n,
            "Δ success (percentage points)",
            (-15, 15),
        )
        a = ax[i + 3]
        scores = q[
            ["neg_energy_spearman", "neg_energy_spearman_lo", "neg_energy_spearman_hi"]
        ].to_numpy()
        forest(a, scores, labels, [k[0] for k in keys], n, "Spearman ρ", (-1.03, 1.03))
    finish(
        f,
        "09_planning",
        "Each row compares a treatment to SVReg. Intervals resample seeds and tasks together. Sparse lift results admit many ties. Undefined bootstrap draws are counted in planning.csv.",
        "10 PushT and 12 Cube seeds   /   50 common goals per task   /   300 candidates, 30 CEM iterations, 30 elites   /   95% intervals",
    )


def modes():
    f, ax = frame(
        10,
        "PushT alignment peaks during treatment, then recedes",
        "Validation lag-one moments on the left. Cube uses centered test covariance at the endpoint. The two concentration measures have different denominators.",
        1,
    )
    t = read("pusht_lag1")
    series(
        ax[0],
        t,
        "pct",
        "align",
        {"A": "SVReg", "E": "Early"},
        "PushT  /  alignment",
        "Training (%)",
        "Mean cosine",
        cut=True,
    )
    series(
        ax[1],
        t,
        "pct",
        "top4",
        {"A": "SVReg", "E": "Early"},
        "PushT  /  top four modes",
        "Training (%)",
        "Squared moment fraction",
        cut=True,
    )
    a = ax[2]
    panel(a, "Cube  /  top four components", "", "Variance fraction")
    v = read("concentration")
    for i, j in enumerate("AELS"):
        x = v[(v.arm == j) & (v.site == "Z")].first_four
        a.scatter(
            i + np.linspace(-0.21, 0.21, len(x)), x, color=colors[j], s=24, alpha=0.85
        )
        a.plot([i - 0.28, i + 0.28], [x.mean()] * 2, c=ink)
    a.set_xticks(range(4), ["SVReg", "Early", "Late", "Slow"])
    finish(
        f,
        "10_modes",
        "Left and center show means and 95% seed intervals. The vertical marks withdrawal. On the right each dot is a projected endpoint, with bars for seed means.",
        "10 PushT seeds, 21 validation snapshots   /   12 Cube seeds, 192-dimensional endpoint codes   /   Visual H1 training weight .003",
    )


if __name__ == "__main__":
    modes()
    histories()
    spectral()
    indicators()
    timing()
    scatter()
    robustness()
    stories()
    plans()
