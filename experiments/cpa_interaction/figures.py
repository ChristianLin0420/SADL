"""Plot only measured outcomes from the paired development study."""

import numpy as np, csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from .analysis import J, O, S, PANELS, read

INK = "#16324A"
GRAY = "#61778B"
LIGHT = "#D6E3E9"
C = "#00796F"
F = "#465FA9"
OLD = "#AD4D22"
PINK = "#F2D6CA"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)


def data(k):
    with (J / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def one(table, **kw):
    rows = [r for r in data(table) if all(r[j] == str(v) for j, v in kw.items())]
    assert len(rows) == 1, (table, kw)
    return rows[0]


def title(a, t):
    a.set_title(t, weight="bold", loc="left", fontsize=11, pad=12)


def grid(a, axis="y"):
    a.set_axisbelow(True)
    a.grid(axis=axis, lw=0.7, color=LIGHT)


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(
            J / (name + "." + ext), bbox_inches="tight", dpi=190, pad_inches=0.12
        )
    plt.close(fig)


def panels():
    f, axs = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained")
    for j, (metric, label) in enumerate(
        [
            ("rotation", "A    Orientation"),
            ("agent", "B    Pusher"),
            ("block", "C    Block position"),
        ]
    ):
        a = axs[j]
        title(a, label)
        grid(a)

        def vals(key):
            return np.array(
                [
                    float(
                        one("probes_seed", key=key, panel="probe", layer="Z", seed=s)[
                            metric
                        ]
                    )
                    for s in S
                ]
            )

        x = np.array([0, 1, 2])
        for key, color, off, name in [
            ("H", GRAY, -0.04, "H1"),
            ("F", F, 0, "Ordinary"),
            ("C", C, 0.04, "Weighted"),
        ]:
            y = np.stack((vals("A"), vals("B"), vals(key)))
            a.plot(x + off, y, alpha=0.22, color=color, lw=1)
            a.plot(x + off, y.mean(1), "-o", lw=2.3, ms=5, color=color, label=name)
        if j == 0:
            a.set_ylabel("Normalized displacement error  ↓")
            a.scatter(
                1 + np.linspace(-0.055, 0.055, 4),
                vals("A") + 0.10,
                color=OLD,
                marker="_",
                s=70,
                zorder=4,
            )
        a.set_xticks(x, ["768", "1,024", "1,280"])
        a.set_xlim(-0.18, 2.2)
        a.set_xlabel("Update")
        if j == 1:
            a.legend(frameon=False, fontsize=9, loc="upper right")
    save(f, "trajectories")


def mechanism():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.45), layout="constrained")
    a = axs[0]
    title(a, "A    Profiled rank-one loss")
    grid(a)
    x = np.linspace(0, np.pi / 2, 150)
    u, v = np.cos(x) ** 2, np.sin(x) ** 2
    for t, c in [(1, F), (4, GRAY), (8, C)]:
        a.plot(
            x * 180 / np.pi,
            4 + t - (4 * u + t * t * v) / (u + t * v),
            color=c,
            lw=2,
            label=f"t = {t}",
        )
    a.legend(frameon=False, fontsize=8)
    a.set_xlabel("Angle from incumbent (degrees)")
    a.set_ylabel("Residual loss")
    a.set_xticks([0, 30, 60, 90])
    a = axs[1]
    title(a, "B    Best fit per training scene")
    grid(a)
    for t, c in [(1, F), (8, C)]:
        rows = [one("rank", panel="train", t=t, rank=r) for r in [1, 2, 4, 8]]
        for metric, style in [("shared", "--"), ("mixed", "-")]:
            a.plot(
                [1, 2, 4, 8],
                [100 * float(r[metric]) for r in rows],
                style + "o",
                lw=2,
                ms=4,
                color=c,
            )
    a.text(
        0.99,
        0.97,
        "Solid   interaction\nDashed   shared",
        ha="right",
        va="top",
        transform=a.transAxes,
        fontsize=9,
    )
    a.set_ylabel("Residual energy (%)")
    a.set_xlabel("Rank")
    a.set_xticks([1, 2, 4, 8])
    a = axs[2]
    title(a, "C    Held-out interaction MSE")
    grid(a)
    labels = ["F", "C", "RF", "RC"]

    def get(name):
        return np.array(
            [
                np.mean([float(one("auxiliary", key=k, axis=p)[name]) for p in PANELS])
                for k in labels
            ]
        )

    x = np.arange(4)
    base = get("basis")
    a.bar(x, base, color=INK, label="Outside command span")
    a.bar(x, get("excess"), bottom=base, color=[F, C, F, C])
    a.axhline(get("zero")[0], ls="--", lw=1.4, color=OLD)
    a.set_xticks(x, ["Ord.", "Wtd.", "Ord.*", "Wtd.*"])
    a.set_ylim(0, 0.15)
    a.text(1.5, 0.135, "Zero interaction", color=OLD, ha="center", fontsize=9)
    a.text(
        1.5,
        0.018,
        "Outside command span",
        color="white",
        weight="bold",
        fontsize=8,
        ha="center",
        bbox=dict(facecolor=INK, pad=2, edgecolor="none"),
    )
    a.set_xlabel("* Corrected rendering")
    save(fig, "mechanism")


def decisions():
    f, (a, b) = plt.subplots(
        1, 2, figsize=(11, 4.2), width_ratios=[1.02, 1.18], layout="constrained"
    )
    title(a, "A    Physical success on 128 natural starts")
    grid(a, "x")
    keys = ["H", "F", "C", "RF", "RC", "Y", "Q", "P", "S"]
    names = [
        "H1",
        "Ordinary",
        "Weighted",
        "Ordinary*",
        "Weighted*",
        "Absolute",
        "Protected ord.",
        "Protected wtd.",
        "Slow",
    ]
    for i, k in enumerate(keys):
        rule = ["native", "fixed", "switch"]
        x = [100 * float(one("decisions", key=k, rule=q)["success"]) for q in rule]
        a.plot([min(x), max(x)], [i] * 2, color=LIGHT, lw=2)
        for j, (c, m, n) in enumerate(
            [(OLD, "s", "Rollout"), (GRAY, "^", "Fixed head"), (C, "o", "Refit head")]
        ):
            a.scatter(
                x[j],
                i,
                color=c,
                marker=m,
                label=n if i == 0 else None,
                s=44,
                zorder=3,
                edgecolor="white",
                linewidth=0.6,
            )
    a.set_yticks(range(len(keys)), names)
    a.invert_yaxis()
    a.set_xlabel("Success (%)     * Corrected rendering")
    a.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, -0.18),
        ncol=3,
        fontsize=8,
    )
    title(b, "B    Weighted minus ordinary")
    b.axvline(0, color=INK, lw=1)
    grid(b, "x")
    pairs = [("C", "F"), ("RC", "RF")]
    metrics = ["natural", "large", "small", "matched", "fixed", "native"]
    for j, (k, ref) in enumerate(pairs):
        for i, name in enumerate(metrics):
            r = one("contrasts", key=k, ref=ref, measure=name)
            p, l, h = [100 * float(r[n]) for n in ("estimate", "lo", "hi")]
            col = [C, F][j]
            b.errorbar(
                p,
                i + 0.2 * j,
                xerr=[[p - l], [h - p]],
                fmt=["o", "s"][j],
                ms=5,
                capsize=2.5,
                color=col,
                label=(["Original", "Corrected"][j] if not i else None),
            )
    b.set_yticks(
        np.arange(6) + 0.1,
        ["Natural", "Large", "Small", "Matched", "Fixed head", "Rollout"],
    )
    b.invert_yaxis()
    b.set_xlabel("Paired difference (pp) with pointwise 95% intervals")
    b.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        fontsize=8,
    )
    save(f, "decisions")


def example():
    ex = np.load(J / "examples.npz")
    fig = plt.figure(figsize=(11.6, 4.7), layout="constrained")
    g = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 4.4])
    for j, k in enumerate(PANELS):
        idx = int(ex[k + "_index"])
        u = np.load(J / (k + "_truth.npz"))["y"][idx, :, :, 8]
        assert (u.max(1) > 0).all() and u.min(0).max() == 0
        for i, name in enumerate(["Pose 1", "Pose 2", "Common goal"]):
            a = fig.add_subplot(g[j, i])
            a.imshow(ex[k][i])
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(name, fontsize=10, weight="bold")
        a = fig.add_subplot(g[j, 3])
        title(a, f"{k.title()}  /  block {idx}       Physical success by command")
        a.imshow(
            u,
            cmap=ListedColormap(["#EDF1F5", "#A4DCCC"]),
            aspect="auto",
            interpolation="nearest",
        )
        for key, c, sym, off in [("RF", F, "s", -0.13), ("RC", OLD, "o", 0.13)]:
            choice = np.load(O / f"7520_{key}.npz")[k + "_score"][idx].argmax(1)
            a.scatter(
                choice,
                np.arange(2) + off,
                marker=sym,
                s=52,
                c=c,
                edgecolor="white",
                linewidth=0.6,
            )
        a.axhline(0.5, color="white", lw=3)
        a.set_xticks([0, 3, 7, 11, 15, 19, 23, 27, 31])
        a.set_yticks([0, 1], ["Pose 1", "Pose 2"])
    save(fig, "examples")


def outcome():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.45), layout="constrained")
    title(a, "A    What prevented a successful command?")
    keys = ["F", "C", "RF", "RC", "F", "C", "RF", "RC"]
    rules = ["switch"] * 4 + ["native"] * 4
    names = ["Ordinary", "Weighted", "Ordinary*", "Weighted*"] * 2
    rows = [one("decisions", key=k, rule=r) for k, r in zip(keys, rules)]
    y = np.arange(8) + np.repeat([0, 0.7], 4)
    t = np.zeros(8)
    for name, col in [("success", C), ("pusher_only", "#D58A58"), ("other", GRAY)]:
        v = (
            np.array([100 * float(q[name]) for q in rows])
            if name != "other"
            else 100 - t
        )
        a.barh(y, v, height=0.75, left=t, color=col)
        if name == "success":
            for i, u in enumerate(v):
                a.text(
                    u - 1.7,
                    y[i],
                    f"{u:.1f}",
                    va="center",
                    ha="right",
                    color="white",
                    fontsize=8.5,
                )
        t += v
    a.set_yticks(
        y,
        [f"{'Refit' if i<4 else 'Rollout'}   {k}" for i, k in enumerate(names)],
        fontsize=9,
    )
    a.set_xlim(0, 100)
    a.set_xlabel("Share of selected commands (%)")
    a.invert_yaxis()
    title(b, "B    Does the direction repeat by seed?")
    grid(b, "x")
    b.axvline(0, color=INK, lw=1.2)
    for i, rule in enumerate(["native", "natural", "matched", "fixed"]):
        for j, (k, r, c) in enumerate([("C", "F", C), ("RC", "RF", F)]):
            q = one("contrasts", key=k, ref=r, measure=rule)
            x = np.array(list(map(float, q["per_seed"].split()))) * 100
            y = i + 0.28 * j
            b.plot([x.min(), x.max()], [y, y], color=c, lw=1)
            b.scatter(
                x,
                y + np.linspace(-0.065, 0.065, 4),
                marker="o",
                edgecolor=c,
                facecolor="white",
                s=29,
            )
            b.scatter(
                x.mean(),
                y,
                marker="D",
                color=c,
                s=35,
                label=["Original", "Corrected"][j] if i == 0 else None,
            )
    b.set_yticks(np.arange(4) + 0.14, ["Rollout", "Refit", "Matched", "Fixed"])
    b.set_xlabel("Weighted minus ordinary (pp)")
    b.set_ylim(3.65, -0.85)
    b.legend(frameon=False, loc="upper left", ncol=2, fontsize=8)
    save(fig, "outcome")


if __name__ == "__main__":
    panels()
    mechanism()
    decisions()
    example()
    outcome()
