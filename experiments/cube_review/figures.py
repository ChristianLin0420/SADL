"""Rebuild all review figures from the archived numerical records."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from experiments.pusht_replication.figures import panel, layout

ROOT = Path("docs/mh_peira/cube")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
arms = "AELS"
names = ["SVReg", "Early", "Late", "Slow"]
ink, blue, rust, gray, teal = "#20242A", "#24577E", "#9F653E", "#787E85", "#197268"
colors = dict(zip(arms, [ink, blue, teal, rust]))
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#AEB7C0",
        "text.color": ink,
        "font.size": 10,
        "svg.fonttype": "none",
        "svg.hashsalt": "cube",
    }
)


def finish(f, name, note):
    f.text(
        0.036,
        0.021,
        "Cube   /   NVIDIA L20Y   /   12 matched seeds   /   5,062 updates   /   SVReg, early H1, late H1 and adapted Slow SVReg.\n"
        + note,
        color="#434A51",
        fontsize=9,
        linespacing=1.45,
    )
    for ext in ["png", "svg"]:
        p = OUT / (name + "." + ext)
        f.savefig(p, dpi=160, metadata={"Date": None} if ext == "svg" else None)
        if ext == "svg":
            p.write_text(
                "\n".join(line.rstrip() for line in p.read_text().splitlines()) + "\n"
            )
    plt.close(f)


def points(a, t, k, title, pct=False, ref=None):
    panel(a, title)
    if ref is not None:
        a.axhline(ref, ls="--", color=gray, lw=1)
    for j, arm in enumerate(arms):
        v = t[t.arm == arm].sort_values("seed")[k].to_numpy()
        a.scatter(
            j + np.linspace(-0.2, 0.2, len(v)),
            v,
            s=22,
            color=colors[arm],
            alpha=0.8,
            edgecolor="white",
            lw=0.4,
        )
        a.plot([j - 0.28, j + 0.28], [np.nanmean(v)] * 2, lw=2.1, color=ink)
    a.set_xticks(range(4), names, fontsize=9)
    a.margins(y=0.12)
    if pct:
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def read(k):
    return pd.read_csv(ROOT / (k + ".csv"))


def line(a, t, m, title, ref=None, which="AELS", band=True):
    panel(a, title)
    if ref is not None:
        a.axhline(ref, lw=1, color=gray, ls=":")
    a.axvline(50, lw=1, color=gray, ls="--")
    for arm, n in zip(arms, names):
        if arm not in which:
            continue
        d = t[t.arm == arm].pivot(index="seed", columns="pct", values=m)
        x = d.columns.to_numpy()
        if band:
            rng = np.random.default_rng(24681)
            v = d.values[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            lo, hi = np.percentile(v, [2.5, 97.5], axis=0)
            a.fill_between(x, lo, hi, color=colors[arm], alpha=0.1, lw=0)
        a.plot(
            x,
            d.mean(),
            color=colors[arm],
            label=n,
            lw=2,
            ls="--" if arm == "L" else "-",
        )
    a.set(xlim=(0, 100), xlabel="Training complete (%)", xticks=range(0, 101, 25))


def legend(a):
    a.legend(
        frameon=False,
        ncol=2,
        fontsize=8,
        loc="best",
        columnspacing=0.7,
        handlelength=1.5,
    )


def learning(t, c):
    f, ax = layout(
        "Early H1 improves height readout in 11 of 12 seeds",
        "Test episodes   /   The primary score integrates height R² over the first half of training. The dashed vertical marks the intervention.",
    )
    line(ax[0], c, "Z_height", "Projected height R²", 0.7)
    legend(ax[0])
    v = t.pivot(index="seed", columns="arm", values="Z_early")
    a = ax[1]
    panel(a, "Early minus SVReg  ·  ΔR²")
    z = v.E - v.A
    a.axvline(0.05, c=gray, ls=":", lw=1)
    a.axvline(0, c=ink, lw=0.8)
    a.barh(range(12), z, color=[blue if j > 0 else rust for j in z], height=0.55)
    a.set_yticks(range(12), z.index, fontsize=8)
    a.invert_yaxis()
    a.set_xlabel("Seed   /   dotted margin +0.05")
    points(ax[2], t, "Z_height", "Final height R²", ref=0.7)
    for a, k, title in zip(
        ax[3:],
        ["Z_arm", "Z_free", "Z_contact"],
        ["Gripper XYZ R²", "Free cube XY R²", "Contact ROC AUC"],
    ):
        line(a, c, k, title)
    finish(
        f,
        "01_acquisition",
        "Curves show seed means with 95% paired-seed bootstrap bands. Dots are individual seeds with mean bars. Dotted height line marks 0.70.",
    )
    f, ax = layout(
        "The expert lift schedule predicts most height variation",
        "A time-only template reaches R² 0.969. Removing the mean of each time bin changes the question to differences between demonstrations.",
    )
    for a, k, title in zip(
        ax[:3],
        ["Z_height", "Z_residual", "Z_beyond_arm"],
        ["Raw height R²", "Residual variance explained", "Added beyond arm and time"],
    ):
        line(a, c, k, title)
    legend(ax[1])
    for a, k, title in zip(
        ax[3:],
        ["Z_incremental", "Z_pair_error", "Z_height_cm"],
        ["Added cube XYZ R² over arm", "Matched height error  ↓", "Height MAE (cm)  ↓"],
    ):
        points(a, t, k, title, ref=1 if k == "Z_pair_error" else None)
    finish(
        f,
        "02_timing",
        "Mean and 95% seed intervals above. Dots and means below. Matched error divides by true height gaps for 34,230 queries.",
    )
    f, ax = layout(
        "Selective non-acquisition is the baseline failure",
        "Validation episodes   /   One row per seed, in order from 4300 to 4311. Cells show each scheduled measurement, including initialization.",
        2,
        2,
    )
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    shades = ["#e6e9ec", teal, rust, "#423853"]
    for a, j, n in zip(ax, arms, names):
        v = read("curves").query("split=='val' and arm==@j")
        h, g = [
            v.pivot(index="seed", columns="pct", values=k)
            for k in ["Z_height", "Z_arm"]
        ]
        a.imshow(
            (h.values >= 0.7) + 2 * (g.values < 0.7).astype(int),
            vmin=0,
            vmax=3,
            aspect="auto",
            cmap=ListedColormap(shades),
            interpolation="nearest",
        )
        a.set_title(n, loc="left", weight="bold")
        a.set_yticks(range(12), h.index, fontsize=7)
        a.set_xticks(range(23), h.columns, fontsize=7)
        a.tick_params(length=0)
        a.axvline(12.5, c=ink, ls="--", lw=1)
    f.legend(
        handles=[
            Patch(color=co, label=la)
            for co, la in zip(
                shades, ["Gripper only", "Both", "Neither", "Height only"]
            )
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.103),
        ncol=4,
        frameon=False,
    )
    finish(
        f,
        "03_events",
        "Horizontal axis gives training completed (%). Colors use R² ≥ 0.70 at a single snapshot. Event classification requires two consecutive observations.",
    )
    f, ax = layout(
        "Delayed learning and loss have different histories",
        "Projected test height R²   /   Top row shows all three late acquisitions. Bottom row shows all three early-H1 loss cases.",
    )
    for a, s, j in zip(ax, [4300, 4305, 4308, 4300, 4303, 4309], "LLLEEE"):
        line(
            a,
            c[c.seed == s],
            "Z_height",
            f"Seed {s}   /   " + ("Late" if j == "L" else "Early"),
            0.7,
            "A" + j,
            False,
        )
        a.set_ylim(-0.05, 1.05)
        legend(a)
    finish(
        f,
        "04_histories",
        "The shared SVReg checkpoint is at 50%. Late H1 begins there. Early H1 ends there. A low starting value does not count as loss.",
    )
    f, ax = layout(
        "Late H1 improves both factors in the shared-checkpoint test",
        "Test episodes   /   Each line connects a baseline run to its matched treatment. The black point is the group mean.",
    )
    for a, (j, k, title) in zip(
        ax,
        [
            (j, k, title)
            for j in "EL"
            for k, title in [
                ("Z_height", "Height R²"),
                ("Z_arm", "Gripper R²"),
                ("Z_free", "Free cube XY R²"),
            ]
        ],
    ):
        panel(a, title)
        d = t.pivot(index="seed", columns="arm", values=k)[["A", j]]
        for x, y in d.values:
            a.plot(
                [0, 1],
                [x, y],
                color=colors[j] if y >= x else rust,
                alpha=0.63,
                lw=1.3,
                marker=".",
                ms=5,
            )
        a.scatter([0, 1], d.mean(), c=ink, s=45, zorder=3, edgecolor="white")
        a.set_xticks([0, 1], ["SVReg", "Early" if j == "E" else "Late"])
        a.set_xlim(-0.25, 1.25)
    finish(
        f,
        "05_tradeoffs",
        "Rust marks decreases. Axes have different scales. All 12 SVReg seeds failed to sustain height readability before the fork.",
    )


def independent(t):
    f, ax = layout(
        "Move the cube or the gripper in isolation",
        "Scene 01   /   Five evenly spaced views of each controlled route. Each row holds the other factor fixed.",
        2,
        5,
    )
    data = np.load(ROOT / "renders.npz")
    f.subplots_adjust(
        left=0.04, right=0.96, top=0.80, bottom=0.17, wspace=0.04, hspace=0.19
    )
    for i, a in enumerate(ax):
        a.imshow(data["cube" if i < 5 else "arm"][i % 5])
        a.set_axis_off()
        a.set_title(
            ("Cube" if i < 5 else "Gripper") + f"  /  pose {i%5*10+1}", fontsize=10
        )
    finish(
        f,
        "06_scenes",
        "24 routes per factor, each with 41 poses. These are tabletop XY tests. No claim about independent lifting follows from them.",
    )
    f, ax = layout(
        "Object displacement improves while paths get rougher",
        "Endpoint probes   /   Error of 1 means the decoder would do as well predicting zero displacement. Smaller is better.",
    )
    r = (
        read("routes")
        .query("site=='Z'")
        .groupby(["arm", "seed", "factor"], as_index=False)
        .mean(numeric_only=True)
    )
    for i, k in enumerate(["cube", "arm"]):
        q = r[r.factor == k]
        n = "Cube" if not i else "Gripper"
        points(ax[3 * i], q, "error", n + " error ratio", ref=1)
        points(ax[3 * i + 1], q, "jag", n + " jaggedness")
        points(ax[3 * i + 2], t, "Z_" + k + "_rho", n + " distance ρ")
    finish(
        f,
        "07_routes",
        "Each dot averages 24 routes or describes 20,000 cross-episode pairs. Jaggedness divides raw path length by smoothed length. Bars show seed means.",
    )
    f, ax = layout(
        "Height readout depends on site and regularization",
        "Test endpoints   /   All penalties and the nonlinear probe are fixed. RBF uses a dictionary of 512 anchors.",
    )
    rid = read("ridges")
    for i, k in enumerate(["Z", "H"]):
        label = "Projection" if i == 0 else "Encoder CLS"
        a = ax[i * 3]
        panel(a, label + "  ·  height R²")
        for j, n in zip(arms, names):
            v = (
                rid[(rid.treatment == j) & (rid.site == k)]
                .groupby("ridge")
                .height.mean()
            )
            a.plot(range(3), v, color=colors[j], marker="o", label=n)
        a.set_xticks(range(3), [".001", "1", "100"])
        a.set_xlabel("Ridge penalty")
        a.set_ylim(0.18, 0.94)
        legend(a)
        points(ax[3 * i + 1], t, k + "_rbf_height", "RBF height R²")
        points(ax[3 * i + 2], t, k + "_free", "Free cube XY R²")
    finish(
        f,
        "08_probes",
        "Lines and horizontal bars show means across training seeds. Dots in the two right columns show all 12 seeds. Primary ridge = 1.",
    )
    f, ax = layout(
        "Contact and release separate the phases of motion",
        "Projected features   /   Contact is reconstructed from pad–cube collisions. Error is absolute vertical distance in centimeters.",
    )
    a = ax[0]
    panel(a, "Contact precision vs recall")
    v = read("pr").query("site=='Z'")
    for j, n in zip(arms, names):
        q = v[v.arm == j].groupby("recall").precision.mean()
        a.plot(q.index, q.values, label=n, c=colors[j])
    a.axhline(25082 / 60800, c=gray, ls=":")
    legend(a)
    a.set(xlabel="Recall", ylabel="Precision")
    for a, k, title in zip(
        ax[1:],
        ["contact", "pr", "touch_cm", "released_cm", "free_cm"],
        [
            "ROC AUC",
            "Average precision",
            "Contact MAE (cm)",
            "After release MAE (cm)",
            "Free MAE (cm)",
        ],
    ):
        points(a, t, "Z_" + k, title)
    finish(
        f,
        "09_contact",
        "Mean precision at 201 recall levels, with contact prevalence dotted. Points are individual seeds. Free and after-release frames can overlap.",
    )


def geometry(t, c):
    f, ax = layout(
        "Capacity and geometry tell different stories",
        "Test snapshots   /   Means and 95% seed intervals. The diagnostic clips sample frames 80–115 at stride five.",
    )
    for a, k, title in zip(
        ax,
        ["energy", "Z_rank", "excitation", "transmission"],
        [
            "Direct H1 energy",
            "Projected effective rank",
            "Excitation fraction",
            "Transmission fraction",
        ],
    ):
        line(a, c, k, title)
    legend(ax[1])
    a = ax[4]
    panel(a, "Projected spectrum")
    r = read("spectra").query("site=='Z'")
    for j, n in zip(arms, names):
        v = r[r.arm == j].groupby("component").share.mean()
        a.plot(v.index, v.values, color=colors[j], label=n)
    a.set(yscale="log", xscale="log", xlabel="Component", ylabel="Variance fraction")
    points(ax[5], t, "Z_rho", "Joint distance ρ")
    finish(
        f,
        "10_geometry",
        "Spectra average normalized endpoint eigenvalues. Joint distance combines gripper and cube XYZ. A higher rank need not preserve distances.",
    )
    f, ax = plt.subplots(4, 5, figsize=(13, 10))
    f.subplots_adjust(
        top=0.84, bottom=0.13, hspace=0.14, wspace=0.17, left=0.08, right=0.925
    )
    f.text(0.036, 0.935, "Same frames, different geometry", fontsize=20, weight="bold")
    f.text(
        0.036,
        0.888,
        "Seed 4300   /   Endpoint projection, PC1 horizontal and PC2 vertical. Each row has its own PCA axes and scale.",
        fontsize=11,
    )
    z = np.load(ROOT / "pca.npz")
    y = z["y"]
    for j, (q, n) in enumerate(
        zip(
            [y[:, 0], y[:, 1], y[:, 2], z["contact"].astype(float), y[:, 5]],
            ["Cube X", "Cube Y", "Height", "Contact", "Gripper Z"],
        )
    ):
        for i, arm in enumerate(arms):
            a = ax[i, j]
            u = z[arm + "Z"]
            sc = a.scatter(
                *u[:, :2].T, c=q, cmap="viridis", s=2, alpha=0.7, rasterized=True, lw=0
            )
            a.set(xticks=[], yticks=[])
            if i == 0:
                a.set_title(n, fontsize=11, weight="bold")
            if j == 0:
                a.set_ylabel(names[i], weight="bold", color=colors[arm])
        box = ax[-1, j].get_position()
        cb = f.colorbar(
            sc,
            cax=f.add_axes([box.x0, 0.097, box.width, 0.009]),
            orientation="horizontal",
            ticks=[q.min(), q.max()],
        )
        cb.ax.tick_params(labelsize=8, length=0)
        cb.set_ticklabels([f"{x:.2f}" for x in [q.min(), q.max()]])
    finish(
        f,
        "11_pca",
        "Each column shares its color scale across rows. Position units are meters. Contact is binary. Seed fixed before training, sampled every thirteenth frame.",
    )
    f, ax = layout(
        "The early intervention clips gradients more often",
        "Paired training   /   Late H1 uses only the second half. Norms are measured before clipping at 1.",
    )
    u = read("training")
    for a, k, n in zip(
        ax[:3],
        ["clipped", "norm_median", "norm_peak"],
        ["Fraction clipped", "Median gradient norm", "Peak gradient norm (log)"],
    ):
        points(a, u, k, n)
    ax[2].set_yscale("log")
    for a, k, title in zip(
        ax[3:],
        ["active_lr", "grad_median", "grad_peak"],
        [
            "Sum of active learning rates",
            "Median gradient ratio",
            "Maximum sampled ratio",
        ],
    ):
        panel(a, title)
        for i, j in enumerate("EL"):
            v = u[u.arm == j][k]
            a.scatter(i + np.linspace(-0.16, 0.16, len(v)), v, c=colors[j], s=22)
            a.plot([i - 0.2, i + 0.2], [v.mean()] * 2, c=ink, lw=2)
        a.set_xticks([0, 1], ["Early", "Late"])
        a.set_xlim(-0.45, 1.45)
    finish(
        f,
        "12_optimization",
        "Ratios compare the weighted H1 gradient norm to the base gradient norm at the latent. Samples span active updates only. Each point is one training seed.",
    )


def planning():
    f, ax = layout(
        "Planning gains remain uncertain on movement goals",
        "Common starts   /   15 already within tolerance, 35 requiring movement. The 18 lift goals form a subset of the movement goals.",
    )
    t = read("planner")
    stats = read("planner_stats")
    for i, (g, n) in enumerate(
        zip(["all", "moved", "lift"], ["All 50", "Movement 35", "Lift 18"])
    ):
        a = ax[i]
        panel(a, n + "  ·  success")
        b = ax[i + 3]
        panel(b, "Difference vs SVReg (pp)")
        b.axhline(0, lw=0.9, ls=":", c=ink)
        q = stats[(stats.group == g) & (stats.metric == "success")].set_index("key")
        for u, js, control in [(a, arms, ""), (b, arms[1:], "A")]:
            for j, k in enumerate(js):
                row = q.loc[k + control]
                lo, mu, hi = row[["cross_lo", "mean", "cross_hi"]] * 100
                u.plot([j, j], [lo, hi], lw=2, c=colors[k])
                u.scatter(j, mu, s=34, color=colors[k])
                u.text(
                    j,
                    hi + 0.055 * (100 * q.cross_hi.max() - 100 * q.cross_lo.min()),
                    f"{mu:.1f}",
                    ha="center",
                    fontsize=9,
                )
            u.set_xticks(range(len(js)), names[-len(js) :], fontsize=9)
            u.margins(x=0.15, y=0.26)
        a.yaxis.set_major_formatter(PercentFormatter(100))
    finish(
        f,
        "13_planning",
        "Success is the first hit within 4 cm in 3D over 50 steps. Bars show 95% intervals resampling paired training seeds and tasks together. pp = percentage points.",
    )
    f, ax = layout(
        "Planning outcomes depend on which goals are counted",
        "Only movement goals   /   Distances are measured at first success or at the 50-step budget. Each dot is a training seed.",
    )
    q = (
        t[t.moved]
        .groupby(["seed", "arm"], as_index=False)[
            ["success", "error_cm", "vertical_cm", "first", "steps"]
        ]
        .mean()
    )
    for a, j, n in zip(
        ax,
        ["success", "error_cm", "vertical_cm", "first", "steps"],
        [
            "Success",
            "3D error (cm)",
            "Vertical error (cm)",
            "First hit if successful (steps)",
            "Steps used",
        ],
    ):
        points(a, q, j, n, pct=j == "success")
    a = ax[5]
    panel(a, "Success by goal")
    v = t[t.moved].groupby(["arm", "task"], as_index=False).mean(numeric_only=True)
    for i, j in enumerate(arms):
        u = v[v.arm == j]
        a.scatter(u.dz_cm, u.success, c=colors[j], alpha=0.65, s=17, label=names[i])
    a.axvline(4, c=gray, lw=1, ls=":")
    a.set_xlabel("Target minus initial height (cm)")
    legend(a)
    finish(
        f,
        "14_goals",
        "Bars show seed means. The last chart plots each task’s fraction of successes over 12 seeds. Targets to the right of the dotted line require lifting.",
    )


if __name__ == "__main__":
    t = read("endpoints")
    c = read("curves").query("split=='test'")
    learning(t, c)
    independent(t)
    geometry(t, c)
    planning()
