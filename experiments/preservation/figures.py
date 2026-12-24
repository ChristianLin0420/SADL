"""Generate all preservation figures from paired records and the scalar model."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from experiments.conditional.phase import coefficient
from .report import E, ROOT, draws, save

out = ROOT / "figures"
out.mkdir(exist_ok=True)
ink = "#132E44"
gray = "#617689"
teal = "#007A6B"
blue = "#395AA0"
red = "#BA4825"
gold = "#AB7413"
light = "#D8E1E9"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": light,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#E6EBF0",
        "grid.linewidth": 0.6,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.titlesize": 11,
        "axes.titlepad": 12,
        "font.size": 10,
        "pdf.fonttype": 42,
    }
)
ep = pd.read_csv(E / "endpoints.csv")
x = ep.query("case=='scarce'")
c = pd.read_csv(E / "curves.csv")
fx = pd.read_csv(E / "effects.csv")
ind = pd.read_csv(E / "independent.csv")


def panels(widths=(1, 1, 1), height=4.2):
    fig, ax = plt.subplots(
        1, len(widths), figsize=(12, height), gridspec_kw={"width_ratios": widths}
    )
    fig.subplots_adjust(left=0.065, right=0.982, bottom=0.23, top=0.86, wspace=0.39)
    return fig, ax


def finish(fig, name, note):
    fig.text(0.015, 0.016, note, color=gray, fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(
            out / (name + "." + ext), bbox_inches="tight", pad_inches=0.1, dpi=185
        )
    plt.close(fig)


def trace(a, frame, metric, col, label, ls="-"):
    group = frame.groupby("step")[metric]
    z = group.mean()
    s = 1.96 * group.sem()
    a.fill_between(z.index, z - s, z + s, color=col, alpha=0.12, lw=0)
    a.plot(z.index, z, ls=ls, lw=1.9, color=col, label=label, marker="o", ms=3.5)


def theory():
    f, ax = panels((1, 1, 1.08))
    a = ax[0]
    h = np.arange(21)
    v = np.array([coefficient(0.95, 0.4, i, 0.2, "CPA")[1] for i in h])
    a.axhline(0, color=ink, lw=0.9)
    a.plot(h, v, color=teal, lw=2, marker="o", ms=3)
    a.scatter([9], [v[9]], color=red, s=32, zorder=4)
    a.annotate(
        "First negative\ncurvature at 9",
        (9, v[9]),
        (10, 0.054),
        arrowprops=dict(arrowstyle="->", color=red),
        color=red,
    )
    a.set(xlabel="Past commands", ylabel="Angular curvature", xticks=[0, 5, 10, 15, 20])
    a.set_title("a   Stability at the incumbent", loc="left")
    a = ax[1]
    vv = np.linspace(0, 0.12, 601)
    s, k, *_ = coefficient(0.95, 0.4, 10, 0.2, "CPA")
    y = (k * 0.5 * vv - s * s * 0.05**2 * vv**2) * 1000
    a.axvspan(0, 0.03, color=teal, alpha=0.10)
    a.plot(vv, y, color=gray, lw=1.7, ls="--")
    a.plot(vv[:151], y[:151], color=teal, lw=2.4)
    a.scatter(0.03, y[150], color=teal, s=44, zorder=4)
    a.annotate(
        "Budget .03",
        (0.03, y[150]),
        (0.052, -0.085),
        arrowprops=dict(arrowstyle="->", color=teal),
        color=teal,
    )
    a.set(
        xlabel="Object fraction  sin² θ",
        ylabel="Loss change  × 1,000",
        xticks=[0, 0.03, 0.06, 0.09, 0.12],
    )
    a.set_title("b   Constrained escape", loc="left")
    a = ax[2]
    groups = pd.read_csv(E / "seed_bounds.csv")
    a.axhline(0.7, color=red, ls="--", lw=1)
    a.text(2.05, 0.712, "Object target", color=red, fontsize=9)
    for j, (_, g) in enumerate(groups.groupby("sample", sort=False)):
        vals = g.component
        a.scatter(
            j + np.random.default_rng(42).uniform(-0.17, 0.17, len(g)),
            vals,
            color=blue if j == 0 else teal,
            lw=0,
            s=16,
            alpha=0.45,
        )
        a.plot([j - 0.23, j + 0.23], [vals.mean()] * 2, color=ink, lw=2)
        a.text(j, 0.905, f"{vals.mean():.3f}", ha="center", weight="bold", fontsize=9)
    a.set(
        xticks=range(5),
        xticklabels=["12*", "12", "64", "256", "1,024"],
        xlabel="Trajectories per seed",
        ylabel="Mean object R² upper bound",
        ylim=(0.54, 0.95),
    )
    a.set_title("c   Arm R² floor of .93", loc="left")
    finish(
        f,
        "theory",
        "a–b   Independent modes, p=.90, q=.95, β=.40, α=.20, ridge=.10   ·   c   k=3, 20 seed contributions and mean, *original sample   ·   CPU",
    )


def allocation():
    f, ax = panels((1, 1, 1.18), 4.35)
    f.subplots_adjust(wspace=0.5)
    for a, key, label in zip(
        ax[:2], ["obj", "arm"], ["a   Object readout", "b   Arm readout"]
    ):
        for m, col, name in [
            ("H1", blue, "H1"),
            ("CPA", red, "CPA"),
            ("KeepCPA", teal, "Protected CPA"),
        ]:
            trace(a, c[(c.case == "scarce") & (c.method == m)], key, col, name)
        a.set(
            xlabel="Updates after warm start",
            ylabel="Held-out R²",
            xticks=[0, 150, 300, 450],
            ylim=(0.14, 1.03),
        )
        a.axhline(0.7, color=gray, ls=":", lw=1)
        a.set_title(label, loc="left")
    ax[1].legend(loc="lower left", frameon=False, fontsize=9)
    a = ax[2]
    names = ["H1", "KeepH1", "KeepShuffle", "Shuffle", "SV"]
    g = fx.query("case=='scarce' and metric=='obj'").set_index("ref")
    a.axvline(0, color=gray, lw=1)
    a.axvline(0.10, color=red, ls="--", lw=1)
    for j, key in enumerate(names):
        r = g.loc[key]
        a.plot([r.lo99, r.hi99], [j, j], lw=1.8, color=teal)
        a.scatter([r.delta], [j], s=30, color=teal)
    a.set(
        yticks=range(5),
        yticklabels=["H1", "P-H1", "P-shuf.", "Shuf.", "SVReg"],
        ylim=(4.45, -0.45),
        xlim=(-0.006, 0.13),
        xlabel="Protected CPA minus reference, ΔR²",
    )
    a.set_title("c   Object gain at endpoint", loc="left")
    finish(
        f,
        "allocation",
        "40 paired seeds   ·   k=3, 150 H1 updates then 450 matched updates   ·   a–b   mean ± 1.96 SE   ·   c   99% paired bootstrap, red line = +.10   ·   L20Y",
    )


def checks():
    f, ax = panels((1, 1, 1.1))
    d = x.query("method=='KeepCPA'")
    a = ax[0]
    a.scatter(
        d.final_train,
        d.heldout,
        s=24,
        alpha=0.78,
        c=np.where(d.heldout > 0.03, red, teal),
        lw=0,
    )
    a.axhline(0.03, color=gray, ls="--", lw=1)
    a.axvline(0.03, color=gray, ls="--", lw=1)
    a.set(xlabel="Training fold error", ylabel="Held-out error")
    a.set_title("a   Budget compliance", loc="left")
    a = ax[1]
    a.plot([0.67, 1], [0.67, 1], lw=1, color=gray, ls="--")
    a.scatter(d.certificate, d.composed_arm, c=teal, s=24, lw=0, alpha=0.7)
    a.set(
        xlabel="Certified lower bound",
        ylabel="Composed arm R²",
        xlim=(0.66, 1.01),
        ylim=(0.66, 1.01),
    )
    a.set_title("b   Decoder guarantee", loc="left")
    a = ax[2]
    q = []
    for g in [x, ind]:
        w = g.pivot(index="seed", columns="method", values="obj")
        q.append(w.KeepCPA - w.H1)
    a.axhline(0, lw=0.9, color=gray)
    a.axvline(0, lw=0.9, color=gray)
    a.scatter(*q, c=teal, alpha=0.7, s=22, lw=0)
    seed = q[0].idxmax()
    a.annotate(
        str(seed),
        (q[0][seed], q[1][seed]),
        (0.34, 0.23),
        arrowprops=dict(arrowstyle="->", color=gray),
    )
    a.set(xlabel="Object gain, 12 trajectories", ylabel="Object gain, 256 trajectories")
    a.set_title("c   Replication by seed", loc="left")
    finish(
        f,
        "audit",
        "Each dot is one of 40 width-three seeds   ·   a   dashed lines at .03   ·   b   equality reference   ·   c   same encoders and fixed probe fit, gains vs H1   ·   L20Y / CPU",
    )


def recovery():
    f, ax = panels()
    for a, case, title in zip(
        ax[:2],
        ["archive", "fresh"],
        ["a   Archived donors (68)", "b   Fresh donors (40)"],
    ):
        for m, col, name, style in [
            ("SV", gray, "SVReg", "-"),
            ("KeepCPA", teal, "Protected CPA", "-"),
            ("KeepH1", blue, "Protected H1", "--"),
        ]:
            trace(
                a,
                c.query("case==@case and method==@m and step<=100"),
                "deficit",
                col,
                name,
                style,
            )
        a.set(
            xlabel="Updates after intervention",
            ylabel="Joint deficit",
            ylim=(-0.015, 0.39),
        )
        a.set_title(title, loc="left")
    ax[0].legend(frameon=False, fontsize=8.6, loc="center right")
    a = ax[2]
    for i, case in enumerate(["archive", "fresh"]):
        d = ep.query("case==@case").pivot(
            index="seed", columns="method", values="deficit"
        )
        diff = 1000 * (d.KeepCPA - d.KeepH1)
        a.scatter(
            i + np.random.default_rng(1).uniform(-0.17, 0.17, len(diff)),
            diff,
            s=17,
            color=blue,
            alpha=0.43,
            lw=0,
        )
        a.plot([i - 0.24, i + 0.24], [diff.mean()] * 2, color=ink, lw=2)
    a.axhline(0, color=gray, ls="--", lw=0.9)
    a.set(
        xticks=[0, 1],
        xticklabels=["Archive", "Fresh"],
        ylabel="Deficit difference  × 1,000",
        xlabel="Protected CPA minus protected H1",
    )
    a.set_title("c   Paired early deficit", loc="left")
    finish(
        f,
        "recovery",
        "k=4   ·   a–b   validation mean ± 1.96 SE, protected trajectories overlap   ·   c   donor dots and means, lower favors CPA   ·   GPU 0, L20Y",
    )


def audit():
    rows = []
    for sample, frame in [("main", x), ("replay", ind)]:
        v = frame.pivot(index="seed", columns="method", values=["arm", "obj"])
        for ref in ["H1", "KeepH1", "KeepShuffle", "All", "ExtraH1"]:
            a = v.arm.KeepCPA - v.arm[ref]
            o = v.obj.KeepCPA - v.obj[ref]
            rows.append(
                dict(
                    sample=sample,
                    reference=ref,
                    median_obj=o.median(),
                    largest=o.max(),
                    largest_seed=o.idxmax(),
                    without_largest=o.drop(o.idxmax()).mean(),
                    protected_wins=int(((o > 0) & (a >= -0.05)).sum()),
                    both_improved=int(((o > 0) & (a > 0)).sum()),
                    **draws(a + o),
                )
            )
    save(pd.DataFrame(rows), "sensitivity")


if __name__ == "__main__":
    theory()
    allocation()
    checks()
    recovery()
    audit()
